/* Bảng điều khiển dự báo giao thông TP.HCM – logic giao diện (cần data.js nạp trước) */

const $ = i => document.getElementById(i);
const f = (x, d = 1) => x.toLocaleString('vi-VN', { maximumFractionDigits: d });
const P = x => f(x * 100) + '%';
const M = [
  'Random Forest',
  'Gradient Boosting',
  'LSTM'
];
const MC = [
  'var(--m0)',
  'var(--m1)',
  'var(--m2)'
];
const LC = [
  '--c0',
  '--c1',
  '--c2',
  '--c3',
  '--c4',
  '--c5'
].map(c => `var(${ c })`);
const L = 'ABCDEF';
const tabs = [
  'Tổng quan',
  'Mô hình',
  'Phân tích lỗi',
  'Tra cứu đường',
  'Bản đồ',
  'Đối chiếu'
];
$('nav').innerHTML = tabs.map((t, i) => `<button data-i="${ i }">${ t }</button>`).join('');
// ----- Điều hướng tab (ghi vị trí tab vào location.hash) -----
function show(i) {
  if (i == 4)
    setTimeout(drawMap, 0);
  document.querySelectorAll('section').forEach((s, j) => s.classList.toggle('on', i == j));
  document.querySelectorAll('nav button').forEach((b, j) => b.classList.toggle('on', i == j));
  location.hash = 't' + i;
}
$('nav').onclick = e => {
  if (e.target.dataset.i != null)
    show(+e.target.dataset.i);
};
// ----- Chế độ sáng/tối -----
const isD = () => getComputedStyle(document.documentElement).getPropertyValue('--bg').trim() == '#10141b';
const sync = () => {
  $('th').classList.toggle('dk', isD());
  $('th').setAttribute('aria-checked', isD());
  if ($('cv').m)
    drawMap();
};
$('th').onclick = () => {
  document.documentElement.dataset.theme = isD() ? 'light' : 'dark';
  sync();
};
matchMedia('(prefers-color-scheme: dark)').onchange = sync;
// ----- Nhóm nút chọn dùng chung -----
function seg(el, opts, cur, cb) {
  $(el).innerHTML = '<div class="seg">' + opts.map((o, i) => `<button class="${ i == cur ? 'on' : '' }" data-i="${ i }">${ o }</button>`).join('') + '</div>';
  $(el).firstChild.onclick = e => {
    if (e.target.dataset.i != null) {
      cb(+e.target.dataset.i);
      seg(el, opts, +e.target.dataset.i, cb);
    }
  };
}

// ===== Tổng quan: KPI, phân bố LOS, kết luận nhanh =====
const R = D.res;
const best = M.reduce((a, b) => R[a].f1_macro > R[b].f1_macro ? a : b);
$('kpi').innerHTML = [
  [
    f(D.n[0], 0),
    'mẫu dữ liệu'
  ],
  [
    f(D.segs, 0),
    'đoạn đường \xB7 ' + f(D.streets, 0) + ' tên đường'
  ],
  [
    P(R[best].accuracy),
    'accuracy tốt nhất (' + best + ')'
  ],
  [
    P(D.n[2] / D.n[0]),
    'dòng chưa có lịch sử vận tốc'
  ]
].map(a => `<div class="c k"><b>${ a[0] }</b><span>${ a[1] }</span></div>`).join('');
$('los').innerHTML = D.los.map((v, i) => `<div style="display:flex;align-items:center;gap:8px;margin:4px 0"><b style="width:16px">${ L[i] }</b><div style="flex:1;background:var(--bd);border-radius:4px;height:18px"><div style="width:${ v / Math.max(...D.los) * 100 }%;background:${ LC[i] };height:100%;border-radius:4px"></div></div><span style="width:90px;font-size:12px;color:var(--mu)">${ f(v, 0) } (${ P(v / D.n[0]) })</span></div>`).join('');
$('qs').innerHTML = `<div class="note">Mô hình tốt nhất: <b>${ best }</b>, F1-macro ${ f(R[best].f1_macro, 3) }.</div><div class="note">Khung giờ khó dự đoán nhất: <b>sáng cao điểm</b> (accuracy ${ P(D.block[0][2]) }), dễ nhất: <b>ban ngày</b> (${ P(D.block[1][2]) }).</div><div class="note">Cả 3 mô hình mạnh ở lớp A và yếu ở lớp C.</div>`;

// ===== Tổng quan: heatmap LOS theo giờ × thứ =====
const WD = [
  'T2',
  'T3',
  'T4',
  'T5',
  'T6',
  'T7',
  'CN'
];
const hc = v => `hsl(${ 130 - v / 5 * 130 },65%,50%)`;
let h = '<table style="min-width:640px"><tr><th></th>' + [...Array(24).keys()].map(i => `<th style="padding:3px">${ i }</th>`).join('') + '</tr>';
D.heat.forEach((r, w) => {
  h += `<tr><td>${ WD[w] }</td>` + r.map((c, i) => !c ? '<td style="padding:3px"></td>' : `<td data-w="${ w }" data-h="${ i }" style="padding:3px;background:${ c[1] < 30 ? 'var(--bd)' : hc(c[0]) };height:24px"></td>`).join('') + '</tr>';
});
$('heat').innerHTML = h + '</table>';
$('heat').onmouseover = $('heat').onclick = e => {
  const d = e.target.dataset;
  if (d.w != null) {
    const c = D.heat[d.w][d.h];
    $('ht').textContent = `${ WD[d.w] } ${ d.h }h: LOS TB ${ f(c[0], 2) } · ${ f(c[1], 0) } mẫu${ c[1] < 30 ? ' (ít mẫu)' : '' }`;
  }
};

// ===== Tab Mô hình: bảng so sánh, ma trận nhầm lẫn, đặc trưng, đường huấn luyện =====
const KM = [
  [
    'accuracy',
    'Accuracy'
  ],
  [
    'precision_macro',
    'Precision (macro)'
  ],
  [
    'recall_macro',
    'Recall (macro)'
  ],
  [
    'f1_macro',
    'F1-macro'
  ],
  [
    'f1_weighted',
    'F1-weighted'
  ]
];
$('mt').innerHTML = '<table><tr><th>Mô hình</th>' + KM.map(k => `<th>${ k[1] }</th>`).join('') + '</tr>' + M.map(m => `<tr><td>${ m }</td>` + KM.map(k => `<td ${ R[m][k[0]] == Math.max(...M.map(x => R[x][k[0]])) ? 'class="good"><b' : '><span' }>${ f(R[m][k[0]], 4) }</${ R[m][k[0]] == Math.max(...M.map(x => R[x][k[0]])) ? 'b' : 'span' }></td>`).join('') + '</tr>').join('') + '</table>';
// ----- Biểu đồ cột nhóm SVG cho 3 mô hình -----
function gb(rows, idx, fmt, max) {
  const W = Math.max(560, rows.length * (M.length * 14 + 16));
  const H = 190;
  const bw = 12;
  let s = `<svg viewBox="0 0 ${ W } ${ H + 24 }" style="min-width:${ Math.min(W, 900) }px">`;
  const lo = Math.min(0, ...rows.flatMap(r => M.map((_, m) => r[idx(m)])));
  const hi = max || Math.max(...rows.flatMap(r => M.map((_, m) => r[idx(m)]))) * 1.1 || 1;
  const y = v => H - (v - lo) / (hi - lo) * (H - 10);
  const gw = W / rows.length;
  s += `<line x1="0" x2="${ W }" y1="${ y(0) }" y2="${ y(0) }" stroke="var(--bd)"/>`;
  rows.forEach((r, i) => {
    const x0 = i * gw + gw / 2 - M.length * bw / 2;
    M.forEach((_, m) => {
      const v = r[idx(m)];
      s += `<rect x="${ x0 + m * bw }" y="${ Math.min(y(v), y(0)) }" width="${ bw - 1 }" height="${ Math.abs(y(v) - y(0)) }" fill="${ MC[m] }" rx="2"><title>${ r[0] } · ${ M[m] }: ${ fmt(v) }</title></rect>`;
    });
    s += `<text x="${ i * gw + gw / 2 }" y="${ H + 14 }" text-anchor="middle">${ r[0].replace(/^\d\. /, '').slice(0, 18) }</text>`;
  });
  return s + '</svg>';
}
$('mb').innerHTML = gb(KM.map(k => [
  k[1],
  ...M.map(m => R[m][k[0]])
]), m => m + 1, x => f(x, 3), 1);
let cmi = 0;
function drawCM() {
  const c = D.cm[M[cmi]];
  $('cm').innerHTML = '<table style="text-align:center"><tr><th></th>' + [...L].map(l => `<th style="text-align:center">dự đoán ${ l }</th>`).join('') + '</tr>' + c.map((r, i) => {
    const t = r.reduce((a, b) => a + b, 0) || 1;
    return `<tr><td>thật ${ L[i] }</td>` + r.map((v, j) => `<td style="text-align:center;background:color-mix(in srgb,var(--ac) ${ Math.round(v / t * 100) }%,transparent);${ v / t > 0.5 ? 'color:#fff' : '' }" title="${ v } mẫu">${ Math.round(v / t * 100) }%</td>`).join('') + '</tr>';
  }).join('') + '</table>';
}
seg('cmsel', M, 0, i => {
  cmi = i;
  drawCM();
});
drawCM();
const fm = Math.max(...D.fi.map(x => x[1]));
$('fi').innerHTML = D.fi.map(x => `<div style="display:flex;gap:8px;align-items:center;font-size:12px;margin:3px 0"><span style="width:130px;overflow:hidden;text-overflow:ellipsis">${ x[0] }</span><div style="flex:1"><div style="width:${ x[1] / fm * 100 }%;height:12px;background:var(--ac);border-radius:3px"></div></div><span style="width:40px;text-align:right">${ f(x[1], 3) }</span></div>`).join('');
(function () {
  const a = D.lh;
  const W = 600;
  const H = 180;
  const x = i => 30 + i / (a.length - 1) * (W - 40);
  const y = v => H - (v - 0.3) / 0.4 * (H - 10);
  let s = `<svg viewBox="0 0 ${ W } ${ H + 20 }">`;
  [
    0.3,
    0.4,
    0.5,
    0.6,
    0.7
  ].forEach(v => s += `<line x1="30" x2="${ W }" y1="${ y(v) }" y2="${ y(v) }" stroke="var(--bd)"/><text x="0" y="${ y(v) + 4 }">${ v }</text>`);
  [
    2,
    3
  ].forEach((k, j) => s += `<polyline fill="none" stroke="${ MC[j] }" stroke-width="2" points="${ a.map((r, i) => x(i) + ',' + y(Math.max(0.3, r[k]))).join(' ') }"/>`);
  $('lh').innerHTML = s + `<text x="30" y="${ H + 16 }">epoch 1</text><text x="${ W - 50 }" y="${ H + 16 }">epoch ${ a.length }</text></svg>`;
}());

// ===== Tab Phân tích lỗi =====
const DS = [
  [
    'Theo giờ',
    D.hour
  ],
  [
    'Theo thứ',
    (() => {
      const o = [
        'T2',
        'T3',
        'T4',
        'T5',
        'T6',
        'T7',
        'CN'
      ];
      return [...D.wd].sort((a, b) => o.indexOf(a[0]) - o.indexOf(b[0]));
    })()
  ],
  [
    'Theo loại đường',
    D.type
  ],
  [
    'Theo khung giờ',
    D.block
  ]
];
const ME = [
  [
    'Accuracy',
    0,
    P,
    1
  ],
  [
    'MAE bậc LOS (thấp tốt)',
    1,
    x => f(x, 2)
  ],
  [
    'Lỗi nặng \u22652 bậc (thấp tốt)',
    2,
    P
  ],
  [
    'Bias (>0: dự đoán tắc hơn thực tế)',
    3,
    x => f(x, 2)
  ]
];
let di = 0;
let mi = 0;
function drawE() {
  const [n, k, fm, mx] = ME[mi];
  const rows = DS[di][1];
  $('lgm').innerHTML = M.map((m, i) => `<span><i style="background:${ MC[i] }"></i>${ m }</span>`).join('');
  $('eb').innerHTML = gb(rows, m => 2 + m * 4 + k, fm, mx);
  $('ed').textContent = n + ' \xB7 ' + rows.map(r => `${ r[0].replace(/^\d\. /, '') }: ${ f(r[1], 0) } mẫu`).join(' | ');
}
seg('ds', DS.map(d => d[0]), 0, i => {
  di = i;
  drawE();
});
seg('ms', ME.map(m => m[0]), 0, i => {
  mi = i;
  drawE();
});
drawE();
$('ring').innerHTML = '<table><tr><th>Khoảng cách</th><th>Mẫu</th><th>Accuracy</th><th>Lỗi nặng</th><th>Bias</th></tr>' + D.ring.map(r => `<tr><td>${ r[0] }</td><td>${ f(r[1], 0) }</td><td>${ P(r[2]) }</td><td>${ P(r[3]) }</td><td>${ f(r[4], 2) }</td></tr>`).join('') + '</table>';

// ===== Tab Tra cứu đường =====
let sk = 1;
let sd = -1;
const SH = [
  'Tên đường',
  'Mẫu',
  'Accuracy',
  'MAE',
  'Lỗi nặng',
  'Bias'
];
function drawS() {
  const q = $('q').value.toLowerCase();
  const r = D.S.filter(x => x[0].toLowerCase().includes(q)).sort((a, b) => sk ? (a[sk] - b[sk]) * sd : a[0].localeCompare(b[0], 'vi'));
  $('st').innerHTML = '<table><tr>' + SH.map((t, i) => `<th data-k="${ i }">${ t }${ i == sk ? sd > 0 ? ' \u25B2' : ' \u25BC' : '' }</th>`).join('') + '</tr>' + r.map(x => `<tr><td>${ x[0] }</td><td>${ x[1] }</td><td class="${ x[2] < 0.4 ? 'bad' : x[2] > 0.8 ? 'good' : '' }">${ P(x[2]) }</td><td>${ f(x[3], 2) }</td><td>${ P(x[4]) }</td><td>${ f(x[5], 2) }</td></tr>`).join('') + '</table>';
}
$('q').oninput = drawS;
$('st').onclick = e => {
  const k = e.target.dataset.k;
  if (k != null) {
    sd = +k == sk ? -sd : -1;
    sk = +k;
    drawS();
  }
};
drawS();
sync();
$('chips').innerHTML = [
  f(D.n[0], 0) + ' mẫu',
  f(D.segs, 0) + ' đoạn đường',
  '3 mô hình',
  'Tập kiểm thử ' + f(D.n[1], 0)
].map(x => `<span>${ x }</span>`).join('');

// ===== Tab Bản đồ (canvas, ô lưới ~1 km) =====
const MV = [
  'Cả ngày',
  'Sáng 6\u20139h',
  'Ban ngày 9\u201316h',
  'Chiều 16\u201319h',
  'Tối & đêm'
];
let mv = 0;
const cvs = $('cv');
function drawMap() {
  const cs = D2.cells[mv];
  const all = D2.cells[0];
  const r = window.devicePixelRatio || 1;
  const la = all.map(c => c[0]);
  const lo = all.map(c => c[1]);
  const a0 = Math.min(...la);
  const a1 = Math.max(...la) + 1;
  const o0 = Math.min(...lo);
  const o1 = Math.max(...lo) + 1;
  const W = cvs.clientWidth;
  const s = W / (o1 - o0);
  const Hh = (a1 - a0) * s;
  cvs.width = W * r;
  cvs.height = Hh * r;
  cvs.style.height = Hh + 'px';
  const x = cvs.getContext('2d');
  x.scale(r, r);
  x.strokeStyle = getComputedStyle(document.body).getPropertyValue('--bd');
  for (let i = a0; i <= a1; i += 5) {
    x.beginPath();
    x.moveTo(0, (a1 - i) * s);
    x.lineTo(W, (a1 - i) * s);
    x.stroke();
  }
  for (let i = o0; i <= o1; i += 5) {
    x.beginPath();
    x.moveTo((i - o0) * s, 0);
    x.lineTo((i - o0) * s, Hh);
    x.stroke();
  }
  cs.forEach(c => {
    x.fillStyle = hc(c[2]);
    x.fillRect((c[1] - o0) * s, (a1 - c[0] - 1) * s, s, s);
  });
  cvs.m = {
    cs,
    a1,
    o0,
    s
  };
}
seg('mvs', MV, 0, i => {
  mv = i;
  drawMap();
});
cvs.onmousemove = cvs.onclick = e => {
  const m = cvs.m;
  const b = cvs.getBoundingClientRect();
  const lo = Math.floor((e.clientX - b.left) / m.s + m.o0);
  const la = Math.floor(m.a1 - (e.clientY - b.top) / m.s);
  const c = m.cs.find(c => c[0] == la && c[1] == lo);
  $('mi').textContent = c ? `~${ (la / 100).toFixed(2) }°N, ${ (lo / 100).toFixed(2) }°E · LOS TB ${ f(c[2], 2) } (${ L[Math.round(c[2])] }) · ${ c[3] } mẫu` : '';
};
addEventListener('resize', drawMap);

// ===== Tab Đối chiếu: thật vs dự đoán =====
$('dl').innerHTML = D2.names.map(n => `<option value="${ n }">`).join('');
function drawC() {
  const q = $('eq').value;
  const i = D2.names.indexOf(q);
  const r = i < 0 ? D2.rows.slice(0, 150) : D2.rows.filter(x => x[0] == i);
  const acc = M.map((_, m) => r.filter(x => x[3] == x[4 + m]).length / r.length);
  $('es').innerHTML = (i < 0 ? 'Hiển thị 150 mẫu đầu. ' : `<b>${ q }</b>: ${ r.length } mẫu. `) + 'Độ đúng: ' + M.map((m, j) => `${ m } ${ P(acc[j]) }`).join(' \xB7 ');
  const B = v => `<span class="bd" style="background:${ LC[v] }">${ L[v] }</span>`;
  const mk = (x, m) => x[3] == x[4 + m] ? '<span class="ok">\u2713</span>' : '<span class="mk">\u2717</span>';
  $('et').innerHTML = '<table><tr><th>Giờ</th><th>Thứ</th><th>Thật</th>' + M.map(m => `<th>${ m }</th>`).join('') + '</tr>' + r.map(x => `<tr><td>${ x[1] }h</td><td>${ WD[x[2]] }</td><td>${ B(x[3]) }</td>` + M.map((_, m) => `<td>${ B(x[4 + m]) } ${ mk(x, m) }</td>`).join('') + '</tr>').join('') + '</table>';
}
$('eq').oninput = drawC;
drawC();
show(+((location.hash.match(/^#t(\d)$/) || [])[1] || 0));
