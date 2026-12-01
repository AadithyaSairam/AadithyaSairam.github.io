// Plain-JS forward pass of the Keras digit CNN (no ML library).
// Architecture: [Conv5x5x32 → Conv5x5x32 → MaxPool] → [Conv3x3x64 → Conv3x3x64 → MaxPool]
//               → Dense 3136→256 → Dense 256→10 (softmax). Weights stored as float16.

function f16ToF32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    out[i] = e === 0 ? s * m * 5.960464477539063e-8
           : e === 31 ? (m ? NaN : s * Infinity)
           : s * (1 + m / 1024) * Math.pow(2, e - 15);
  }
  return out;
}

export async function loadModel(base) {
  const [man, buf] = await Promise.all([
    fetch(base + 'manifest.json').then(r => r.json()),
    fetch(base + 'weights.bin').then(r => r.arrayBuffer()),
  ]);
  const all = f16ToF32(new Uint16Array(buf));
  const W = {};
  for (const t of man) {
    W[t.layer] ??= {};
    W[t.layer][t.t] = { data: all.subarray(t.offset, t.offset + t.count), shape: t.shape };
  }
  return W;
}

// x: Float32Array H*W*C (channels last). kernel shape [kh, kw, ci, co], 'same' padding, ReLU.
function conv(x, H, Wd, C, k, b) {
  const [kh, kw, , co] = k.shape, K = k.data, B = b.data;
  const ph = kh >> 1, pw = kw >> 1, out = new Float32Array(H * Wd * co);
  const acc = new Float32Array(co);
  for (let y = 0; y < H; y++) for (let x0 = 0; x0 < Wd; x0++) {
    acc.set(B);
    for (let i = 0; i < kh; i++) {
      const yy = y + i - ph; if (yy < 0 || yy >= H) continue;
      for (let j = 0; j < kw; j++) {
        const xx = x0 + j - pw; if (xx < 0 || xx >= Wd) continue;
        const xi = (yy * Wd + xx) * C, ki = (i * kw + j) * C * co;
        for (let c = 0; c < C; c++) {
          const v = x[xi + c]; if (v === 0) continue;
          const kr = ki + c * co;
          for (let o = 0; o < co; o++) acc[o] += v * K[kr + o];
        }
      }
    }
    const oi = (y * Wd + x0) * co;
    for (let o = 0; o < co; o++) out[oi + o] = acc[o] > 0 ? acc[o] : 0;
  }
  return out;
}

function pool(x, H, Wd, C) {
  const h = H >> 1, w = Wd >> 1, out = new Float32Array(h * w * C);
  for (let y = 0; y < h; y++) for (let x0 = 0; x0 < w; x0++) for (let c = 0; c < C; c++) {
    let m = -Infinity;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++)
      m = Math.max(m, x[((2 * y + dy) * Wd + 2 * x0 + dx) * C + c]);
    out[(y * w + x0) * C + c] = m;
  }
  return out;
}

function dense(x, k, b, relu) {
  const [ni, no] = k.shape, K = k.data, out = Float32Array.from(b.data);
  for (let i = 0; i < ni; i++) { const v = x[i]; if (v === 0) continue; const r = i * no; for (let o = 0; o < no; o++) out[o] += v * K[r + o]; }
  if (relu) for (let o = 0; o < no; o++) if (out[o] < 0) out[o] = 0;
  return out;
}

// input: Float32Array(784), values 0..1, white digit on black (MNIST convention)
export function predict(W, input) {
  let x = conv(input, 28, 28, 1, W.conv2d.k, W.conv2d.b);
  x = conv(x, 28, 28, 32, W.conv2d_1.k, W.conv2d_1.b);
  x = pool(x, 28, 28, 32);
  x = conv(x, 14, 14, 32, W.conv2d_2.k, W.conv2d_2.b);
  x = conv(x, 14, 14, 64, W.conv2d_3.k, W.conv2d_3.b);
  x = pool(x, 14, 14, 64);
  x = dense(x, W.dense.k, W.dense.b, true);
  const z = dense(x, W.dense_1.k, W.dense_1.b, false);
  const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
  return Array.from(e, v => v / s);
}

// MNIST-style preprocessing: grayscale ink map (0..1, ink = high) of any size →
// crop to ink, scale longest side to 20 px, centre by centre of mass in a 28×28 frame.
export function toMnist(ink, w, h, thresh = 0.15) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
    if (ink[y * w + x] > thresh) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (x1 < 0) return null;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = 20 / Math.max(bw, bh);
  const tw = Math.max(1, Math.round(bw * s)), th = Math.max(1, Math.round(bh * s));
  // area-average downsample of the crop into tw×th
  const small = new Float32Array(tw * th);
  for (let ty = 0; ty < th; ty++) for (let tx = 0; tx < tw; tx++) {
    const sx0 = x0 + tx / s, sx1 = x0 + (tx + 1) / s, sy0 = y0 + ty / s, sy1 = y0 + (ty + 1) / s;
    let sum = 0, n = 0;
    for (let y = Math.floor(sy0); y < Math.ceil(sy1); y++) for (let x = Math.floor(sx0); x < Math.ceil(sx1); x++) {
      if (x < 0 || y < 0 || x >= w || y >= h) continue; sum += ink[y * w + x]; n++;
    }
    small[ty * tw + tx] = n ? sum / n : 0;
  }
  let mx = 0, my = 0, mt = 0;
  for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) { const v = small[y * tw + x]; mx += v * x; my += v * y; mt += v; }
  const ox = Math.round(14 - (mt ? mx / mt : tw / 2)), oy = Math.round(14 - (mt ? my / mt : th / 2));
  const out = new Float32Array(784);
  for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) {
    const X = x + ox, Y = y + oy;
    if (X >= 0 && Y >= 0 && X < 28 && Y < 28) out[Y * 28 + X] = Math.min(1, small[y * tw + x]);
  }
  return out;
}
