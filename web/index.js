const DATA_URL = "./data/movielens_studio.json?v=1";

const GENRE_COLORS = {
    "Sci-Fi": "#38BDF8",
    "Animation": "#F59E0B",
    "Children": "#FBBF24",
    "Crime": "#FF5A36",
    "Film-Noir": "#FB7185",
    "Drama": "#A78BFA",
    "Romance": "#34D399",
    "Comedy": "#2DD4BF",
    "Horror": "#F87171",
    "Thriller": "#F97316",
    "Action": "#60A5FA",
    "Adventure": "#818CF8",
};

const state = {
    data: null,
    mode: "attention",
    personaId: "drift",
    history: [],
    targetIdx: 0,
    crossModel: "dcn_v2",
    selectedCell: [1, 2],
    genderIdx: 0,
    ageIdx: 2,
    occIdx: 0,
    latentFilter: "all",
    selectedMovieIdx: 0,
    pointPositions: [],
    matrixRect: null,
};

const els = {
    status: document.getElementById("data-status"),
    modeTabs: document.getElementById("mode-tabs"),
    subLabel: document.getElementById("sub-label"),
    subTabs: document.getElementById("sub-tabs"),
    stageTitle: document.getElementById("stage-title"),
    pillLatency: document.getElementById("pill-latency"),
    pillMetric: document.getElementById("pill-metric"),
    stageHint: document.getElementById("stage-hint"),
    stageLegend: document.getElementById("stage-legend"),
    canvas: document.getElementById("stage-canvas"),
    panelAttention: document.getElementById("panel-attention"),
    panelCrossing: document.getElementById("panel-crossing"),
    panelLatent: document.getElementById("panel-latent"),
    targetSelect: document.getElementById("target-movie-select"),
    contrastChips: document.getElementById("contrast-chips"),
    historyChips: document.getElementById("history-chips"),
    intuitionBanner: document.getElementById("intuition-banner"),
    attentionScores: document.getElementById("attention-scores"),
    attentionReadout: document.getElementById("attention-readout"),
    crossGender: document.getElementById("cross-gender"),
    crossAge: document.getElementById("cross-age"),
    crossOcc: document.getElementById("cross-occ"),
    crossReadout: document.getElementById("cross-readout"),
    crossRankLabel: document.getElementById("cross-rank-label"),
    crossTop5: document.getElementById("cross-top5"),
    latentSelect: document.getElementById("latent-movie-select"),
    latentReadout: document.getElementById("latent-readout"),
    latentNeighbors: document.getElementById("latent-neighbors"),
    autorecBars: document.getElementById("autorec-bars"),
    benchSubtitle: document.getElementById("bench-subtitle"),
    benchRatingBody: document.querySelector("#bench-rating-table tbody"),
    benchCtrBody: document.querySelector("#bench-ctr-table tbody"),
};

/* --- Exact TF2 / Keras 3 forward-pass primitives in JavaScript --- */

function sigmoid(x) {
    if (x > 40) return 1;
    if (x < -40) return 0;
    return 1 / (1 + Math.exp(-x));
}

function matVec(vec, w, b) {
    const inDim = vec.length;
    const outDim = b.length;
    const out = new Float32Array(outDim);
    for (let j = 0; j < outDim; j++) {
        let sum = b[j];
        for (let i = 0; i < inDim; i++) {
            sum += vec[i] * w[i][j];
        }
        out[j] = sum;
    }
    return out;
}

function matVecNoBias(vec, w) {
    const inDim = vec.length;
    const outDim = w[0].length;
    const out = new Float32Array(outDim);
    for (let j = 0; j < outDim; j++) {
        let sum = 0;
        for (let i = 0; i < inDim; i++) {
            sum += vec[i] * w[i][j];
        }
        out[j] = sum;
    }
    return out;
}

function dice(x, params) {
    const out = new Float32Array(x.length);
    const mean = params.moving_mean;
    const vari = params.moving_var;
    const alpha = params.alpha;
    const eps = params.eps;
    for (let i = 0; i < x.length; i++) {
        const xn = (x[i] - mean[i]) / Math.sqrt(vari[i] + eps);
        const p = sigmoid(xn);
        out[i] = p * x[i] + (1 - p) * alpha[i] * x[i];
    }
    return out;
}

function concatArrays(arrays) {
    let total = 0;
    for (const a of arrays) total += a.length;
    const out = new Float32Array(total);
    let offset = 0;
    for (const a of arrays) {
        out.set(a, offset);
        offset += a.length;
    }
    return out;
}

function runDinInference(historyIdxs, targetIdx) {
    const dw = state.data.din_weights;
    const target = state.data.movies[targetIdx];
    const q = target.din_vec;
    const dim = q.length;
    const attScores = [];
    const pooled = new Float32Array(dim);

    for (let t = 0; t < historyIdxs.length; t++) {
        const key = state.data.movies[historyIdxs[t]].din_vec;
        const diff = new Float32Array(dim);
        const prod = new Float32Array(dim);
        for (let i = 0; i < dim; i++) {
            diff[i] = key[i] - q[i];
            prod[i] = key[i] * q[i];
        }
        const attIn = concatArrays([key, q, diff, prod]);
        const h1 = dice(matVec(attIn, dw.att_fc1.w, dw.att_fc1.b), dw.att_dice1);
        const score = matVec(h1, dw.att_fc2.w, dw.att_fc2.b)[0];
        attScores.push(score);
        for (let i = 0; i < dim; i++) {
            pooled[i] += score * key[i];
        }
    }

    const mlpIn = concatArrays([pooled, q, dw.mean_context, [target.year_norm]]);
    const m0 = dice(matVec(mlpIn, dw.mlp_fc0.w, dw.mlp_fc0.b), dw.mlp_dice0);
    const m1 = dice(matVec(m0, dw.mlp_fc1.w, dw.mlp_fc1.b), dw.mlp_dice1);
    const logit = matVec(m1, dw.out.w, dw.out.b)[0];
    return { prob: sigmoid(logit), attScores };
}

function runDienInference(historyIdxs, targetIdx) {
    const dw = state.data.dien_weights;
    const target = state.data.movies[targetIdx];
    const q = target.dien_vec;
    const u = q.length;
    const gp = dw.gru;
    const ap = dw.augru;

    // 1. Interest Extractor GRU (Keras reset_after=True, gate order [z, r, h])
    let hPrev = new Float32Array(u);
    const hSeq = [];
    for (let t = 0; t < historyIdxs.length; t++) {
        const x = state.data.movies[historyIdxs[t]].dien_vec;
        const mx = matVec(x, gp.kernel, gp.bias_in);
        const mr = matVec(hPrev, gp.recurrent_kernel, gp.bias_rec);
        const hNext = new Float32Array(u);
        for (let j = 0; j < u; j++) {
            const z = sigmoid(mx[j] + mr[j]);
            const r = sigmoid(mx[u + j] + mr[u + j]);
            const hh = Math.tanh(mx[2 * u + j] + r * mr[2 * u + j]);
            hNext[j] = z * hPrev[j] + (1 - z) * hh;
        }
        hPrev = hNext;
        hSeq.push(hPrev);
    }

    // 2. Masked bilinear attention: softmax((h_t @ W_att) · q)
    const raw = [];
    let maxRaw = -Infinity;
    for (let t = 0; t < hSeq.length; t++) {
        const proj = matVecNoBias(hSeq[t], dw.W_att);
        let dot = 0;
        for (let j = 0; j < u; j++) dot += proj[j] * q[j];
        raw.push(dot);
        if (dot > maxRaw) maxRaw = dot;
    }

    const attWeights = [];
    if (hSeq.length > 0) {
        let sumExp = 0;
        for (let t = 0; t < raw.length; t++) {
            const e = Math.exp(raw[t] - maxRaw);
            attWeights.push(e);
            sumExp += e;
        }
        for (let t = 0; t < attWeights.length; t++) {
            attWeights[t] /= sumExp > 0 ? sumExp : 1;
        }
    }

    // 3. Attentional Update-Gate GRU (AUGRU)
    let s = new Float32Array(u);
    const gateNorms = [];
    for (let t = 0; t < hSeq.length; t++) {
        const xt = hSeq[t];
        const at = attWeights[t];
        const rPre = new Float32Array(u);
        const uPre = new Float32Array(u);
        const rVec = new Float32Array(u);
        const uPrime = new Float32Array(u);
        const rs = new Float32Array(u);
        let gateSum = 0;

        for (let j = 0; j < u; j++) {
            let rv = ap.b_r[j];
            let uv = ap.b_u[j];
            for (let i = 0; i < u; i++) {
                rv += xt[i] * ap.W_r[i][j] + s[i] * ap.U_r[i][j];
                uv += xt[i] * ap.W_u[i][j] + s[i] * ap.U_u[i][j];
            }
            rPre[j] = rv;
            uPre[j] = uv;
            rVec[j] = sigmoid(rv);
            uPrime[j] = at * sigmoid(uv);
            rs[j] = rVec[j] * s[j];
            gateSum += uPrime[j];
        }

        const nextS = new Float32Array(u);
        for (let j = 0; j < u; j++) {
            let hv = ap.b_h[j];
            for (let i = 0; i < u; i++) {
                hv += xt[i] * ap.W_h[i][j] + rs[i] * ap.U_h[i][j];
            }
            const cand = Math.tanh(hv);
            nextS[j] = (1 - uPrime[j]) * s[j] + uPrime[j] * cand;
        }
        s = nextS;
        gateNorms.push(gateSum / u);
    }

    const mlpIn = concatArrays([s, q, dw.mean_context, [target.year_norm]]);
    const m0 = dice(matVec(mlpIn, dw.mlp_fc0.w, dw.mlp_fc0.b), dw.mlp_dice0);
    const m1 = dice(matVec(m0, dw.mlp_fc1.w, dw.mlp_fc1.b), dw.mlp_dice1);
    const logit = matVec(m1, dw.out.w, dw.out.b)[0];
    return { prob: sigmoid(logit), attWeights, gateNorms };
}

function getProfileOffset(gIdx, aIdx, oIdx) {
    const opts = state.data.profile_options;
    const nM = state.data.profile_scores.num_movies;
    return (((gIdx * opts.ages.length) + aIdx) * opts.occupations.length + oIdx) * nM;
}

function cosineSim(a, b) {
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    const denom = Math.sqrt(na) * Math.sqrt(nb);
    return denom > 1e-12 ? dot / denom : 0;
}

function findMetric(name) {
    return state.data.benchmarks.find((m) => m.model === name) || null;
}

/* --- Canvas helpers --- */

function resizeCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = els.canvas.getBoundingClientRect();
    const w = Math.max(220, Math.round(rect.width));
    const h = Math.max(200, Math.round(rect.height));
    if (els.canvas.width !== Math.round(w * dpr) || els.canvas.height !== Math.round(h * dpr)) {
        els.canvas.width = Math.round(w * dpr);
        els.canvas.height = Math.round(h * dpr);
    }
    const ctx = els.canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
}

function genreColor(genre) {
    return GENRE_COLORS[genre] || "#94A3B8";
}

function clearStage(ctx, w, h) {
    ctx.fillStyle = "#101218";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(255,255,255,0.045)";
    ctx.lineWidth = 1;
    const step = 36;
    for (let x = step; x < w; x += step) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
    }
    for (let y = step; y < h; y += step) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
    }
}

/* --- Rendering: Mode 1 (Attention) --- */

function drawAttentionCanvas(dinRes, dienRes) {
    const { ctx, w, h } = resizeCanvas();
    clearStage(ctx, w, h);

    const n = state.history.length;
    const target = state.data.movies[state.targetIdx];

    if (n === 0) {
        ctx.fillStyle = "#B8BAC6";
        ctx.font = "600 13px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Tap any movie chip to build a chronological watch history.", w / 2, h / 2);
        return;
    }

    const compact = w < 420;
    const padL = compact ? 36 : 44;
    const padR = compact ? 14 : 24;
    const padT = 46;
    const padB = 92;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    // Header inside canvas showing target query
    ctx.fillStyle = "#F4F0E6";
    ctx.font = `${compact ? "700 10.5px" : "700 12px"} ui-monospace, SFMono-Regular, monospace`;
    ctx.textAlign = "left";
    ctx.fillText(`TARGET → ${target.short_title.toUpperCase()} (${target.genre})`, padL, 24, w - padL - padR);

    // Normalize DIN absolute scores & DIEN gate norms to [0, 1] relative to max for side-by-side comparison.
    const dinAbs = dinRes.attScores.map((s) => Math.abs(s));
    const maxDin = Math.max(0.05, ...dinAbs);
    const maxGate = Math.max(0.02, ...dienRes.gateNorms);

    // Horizontal guides
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.fillStyle = "#8C91A3";
    ctx.font = "600 10px ui-monospace, SFMono-Regular, monospace";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
        const frac = i / 4;
        const y = padT + plotH * (1 - frac);
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();
        ctx.fillText(`${Math.round(frac * 100)}%`, padL - 8, y + 3);
    }

    const slotW = plotW / n;
    const barW = Math.max(8, Math.min(24, slotW * 0.3));
    const gap = Math.max(2, barW * 0.18);

    // Draw paired bars per history step (older left -> newer right)
    for (let t = 0; t < n; t++) {
        const movie = state.data.movies[state.history[t]];
        const cx = padL + slotW * (t + 0.5);

        const dinH = (dinAbs[t] / maxDin) * (plotH - 8);
        const dienH = (dienRes.gateNorms[t] / maxGate) * (plotH - 8);

        // DIN bar (Signal Orange)
        ctx.fillStyle = "#FF5A36";
        ctx.beginPath();
        ctx.roundRect(cx - barW - gap / 2, padT + plotH - dinH, barW, dinH, [4, 4, 0, 0]);
        ctx.fill();

        // DIEN AUGRU gate bar (Sky Cyan)
        ctx.fillStyle = "#38BDF8";
        ctx.beginPath();
        ctx.roundRect(cx + gap / 2, padT + plotH - dienH, barW, dienH, [4, 4, 0, 0]);
        ctx.fill();

        // Genre dot beneath axis
        ctx.fillStyle = genreColor(movie.genre);
        ctx.beginPath();
        ctx.arc(cx, padT + plotH + 14, 4, 0, Math.PI * 2);
        ctx.fill();

        // Rotated movie short title
        ctx.save();
        ctx.translate(cx, padT + plotH + 26);
        ctx.rotate(-0.42);
        ctx.fillStyle = "#D4D7E2";
        ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.textAlign = "right";
        const label = movie.short_title.length > 13 ? movie.short_title.slice(0, 12) + "…" : movie.short_title;
        ctx.fillText(label, 2, 4);
        ctx.restore();

        // Step index
        ctx.fillStyle = "#7D8294";
        ctx.font = "600 9px ui-monospace, SFMono-Regular, monospace";
        ctx.textAlign = "center";
        ctx.fillText(`t${t + 1}`, cx, padT + plotH - Math.max(dinH, dienH) - 6);
    }

    // Recency arrow along bottom
    ctx.strokeStyle = "rgba(255,255,255,0.22)";
    ctx.beginPath();
    ctx.moveTo(padL, h - 14);
    ctx.lineTo(w - padR, h - 14);
    ctx.stroke();
    ctx.fillStyle = "#8C91A3";
    ctx.font = "600 9px ui-monospace, SFMono-Regular, monospace";
    ctx.textAlign = "left";
    ctx.fillText("OLDEST", padL, h - 20);
    ctx.textAlign = "right";
    ctx.fillText("MOST RECENT →", w - padR, h - 20);
}

/* --- Rendering: Mode 2 (Feature Crossing Heatmap) --- */

function drawCrossingCanvas() {
    const { ctx, w, h } = resizeCanvas();
    clearStage(ctx, w, h);

    const names = state.data.field_names;
    const mat = state.data.cross_matrices[state.crossModel];
    const n = names.length;
    const compact = w < 460;

    const titleMap = {
        wide_and_deep: "WIDE & DEEP · EXPLICIT CROSS MAGNITUDE",
        pnn: "IPNN · MEAN |<eᵢ, eⱼ>| INNER PRODUCT",
        dcn_v2: "DCN-v2 · Σₗ ‖Wₗ[i, j]‖_F BLOCK NORM",
    };
    ctx.fillStyle = "#F4F0E6";
    ctx.font = `${compact ? "700 10px" : "700 11.5px"} ui-monospace, SFMono-Regular, monospace`;
    ctx.textAlign = "center";
    ctx.fillText(titleMap[state.crossModel], w / 2, 22, w - 24);

    // Measure row label widths dynamically so labels never crowd or clip on 360px screens
    ctx.font = `${compact ? "700 9.5px" : "700 10.5px"} ui-monospace, SFMono-Regular, monospace`;
    const rowLabels = names.map((nm) => (compact && nm === "Occupation" ? "Occup." : nm));
    const maxRowW = Math.max(...rowLabels.map((lbl) => ctx.measureText(lbl).width));

    const leftPad = Math.ceil(maxRowW) + 14;
    const rightPad = compact ? 24 : 30;
    const startY = compact ? 78 : 68;
    const botPad = 14;
    const gridSize = Math.max(132, Math.min(w - leftPad - rightPad, h - startY - botPad));
    const cell = gridSize / n;
    const startX = Math.round(leftPad + (w - leftPad - rightPad - gridSize) / 2);
    state.matrixRect = { x: startX, y: startY, size: gridSize, cell, n };

    for (let r = 0; r < n; r++) {
        for (let c = 0; c < n; c++) {
            const val = mat[r][c];
            const x = startX + c * cell;
            const y = startY + r * cell;
            // Interpolate Obsidian (#1B1E2A) -> Cobalt (#1E4DD8) -> Signal Orange (#FF5A36)
            let fill;
            if (val < 0.5) {
                const t = val * 2;
                const red = Math.round(27 + t * (30 - 27));
                const grn = Math.round(30 + t * (77 - 30));
                const blu = Math.round(42 + t * (216 - 42));
                fill = `rgb(${red},${grn},${blu})`;
            } else {
                const t = (val - 0.5) * 2;
                const red = Math.round(30 + t * (255 - 30));
                const grn = Math.round(77 + t * (90 - 77));
                const blu = Math.round(216 + t * (54 - 216));
                fill = `rgb(${red},${grn},${blu})`;
            }
            ctx.fillStyle = fill;
            ctx.beginPath();
            ctx.roundRect(x + 2, y + 2, cell - 4, cell - 4, 6);
            ctx.fill();

            if (state.selectedCell[0] === r && state.selectedCell[1] === c) {
                ctx.strokeStyle = "#F4F0E6";
                ctx.lineWidth = 2.2;
                ctx.beginPath();
                ctx.roundRect(x + 2, y + 2, cell - 4, cell - 4, 6);
                ctx.stroke();
            }

            if (cell >= 30) {
                ctx.fillStyle = val > 0.35 ? "#FFFFFF" : "#C5CAD6";
                ctx.font = `${cell < 40 ? "700 9px" : "700 10.5px"} ui-monospace, SFMono-Regular, monospace`;
                ctx.textAlign = "center";
                ctx.fillText(val.toFixed(2), x + cell / 2, y + cell / 2 + 3.5);
            }
        }

        // Row labels
        ctx.fillStyle = "#D4D7E2";
        ctx.font = `${compact ? "700 9.5px" : "700 10.5px"} ui-monospace, SFMono-Regular, monospace`;
        ctx.textAlign = "right";
        ctx.fillText(rowLabels[r], startX - 8, startY + r * cell + cell / 2 + 3.5);

        // Column headers: tilt -38deg whenever cell < 56 so parallel headers never overlap
        const colLabel = names[r] === "Occupation" ? "Occup." : names[r];
        ctx.save();
        if (cell < 56) {
            ctx.translate(startX + r * cell + cell * 0.38, startY - 8);
            ctx.rotate(-0.66);
            ctx.textAlign = "left";
            ctx.fillStyle = "#D4D7E2";
            ctx.font = "700 9.5px ui-monospace, SFMono-Regular, monospace";
            ctx.fillText(colLabel, 0, 0);
        } else {
            ctx.translate(startX + r * cell + cell / 2, startY - 10);
            ctx.textAlign = "center";
            ctx.fillStyle = "#D4D7E2";
            ctx.font = "700 10.5px ui-monospace, SFMono-Regular, monospace";
            ctx.fillText(colLabel, 0, 0);
        }
        ctx.restore();
    }
}

/* --- Rendering: Mode 3 (Latent Space PCA) --- */

function getNeighbors(movieIdx, k = 5) {
    const src = state.data.movies[movieIdx].din_vec;
    return state.data.movies
        .filter((m) => m.idx !== movieIdx)
        .map((m) => ({ movie: m, sim: cosineSim(src, m.din_vec) }))
        .sort((a, b) => b.sim - a.sim)
        .slice(0, k);
}

function drawLatentCanvas(neighbors) {
    const { ctx, w, h } = resizeCanvas();
    clearStage(ctx, w, h);

    const compact = w < 440;
    const padX = compact ? 20 : 40;
    const padY = compact ? 38 : 44;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;
    const neighborSet = new Set(neighbors.map((n) => n.movie.idx));
    const sel = state.data.movies[state.selectedMovieIdx];

    ctx.fillStyle = "#F4F0E6";
    ctx.font = `${compact ? "700 10px" : "700 11.5px"} ui-monospace, SFMono-Regular, monospace`;
    ctx.textAlign = "left";
    ctx.fillText(
        compact ? "2D PCA · LEARNED MOVIE MAP" : "MOVIELENS 2D PCA · LEARNED MOVIE EMBEDDING MAP",
        padX,
        24,
        w - padX * 2
    );

    // Axis crosshairs
    const cx0 = padX + plotW / 2;
    const cy0 = padY + plotH / 2;
    ctx.strokeStyle = "rgba(255,255,255,0.1)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, cy0);
    ctx.lineTo(w - padX, cy0);
    ctx.moveTo(cx0, padY);
    ctx.lineTo(cx0, h - padY);
    ctx.stroke();

    const toPx = (m) => ({
        px: padX + ((m.x + 1.08) / 2.16) * plotW,
        py: padY + ((1.08 - m.y) / 2.16) * plotH,
    });

    const selPx = toPx(sel);

    // Draw connecting cosine neighbor links first
    ctx.strokeStyle = "rgba(255, 90, 54, 0.52)";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 4]);
    for (const n of neighbors) {
        const np = toPx(n.movie);
        ctx.beginPath();
        ctx.moveTo(selPx.px, selPx.py);
        ctx.lineTo(np.px, np.py);
        ctx.stroke();
    }
    ctx.setLineDash([]);

    // Draw points
    state.pointPositions = [];
    for (const m of state.data.movies) {
        const { px, py } = toPx(m);
        state.pointPositions.push({ idx: m.idx, px, py });

        const matchesFilter = state.latentFilter === "all" || m.genre === state.latentFilter;
        const isSel = m.idx === sel.idx;
        const isNbr = neighborSet.has(m.idx);
        const radius = isSel ? 9 : isNbr ? 6.5 : 4.5;

        ctx.globalAlpha = matchesFilter || isSel || isNbr ? 1 : 0.22;
        ctx.fillStyle = isSel ? "#FF5A36" : genreColor(m.genre);
        ctx.beginPath();
        ctx.arc(px, py, radius, 0, Math.PI * 2);
        ctx.fill();

        if (isSel || isNbr) {
            ctx.strokeStyle = isSel ? "#FFFFFF" : "rgba(255,255,255,0.75)";
            ctx.lineWidth = isSel ? 2.2 : 1.3;
            ctx.stroke();
        }
        ctx.globalAlpha = 1;
    }

    // Guaranteed zero-overlap label placement (8-direction radial search + grid scan fallback)
    const labelTargets = [sel, ...neighbors.slice(0, 3).map((n) => n.movie)];
    const protectedDots = labelTargets.map((m) => toPx(m));
    const placed = [];

    const rectsOverlap = (ax, ay, aw, ah, bx, by, bw, bh, pad) =>
        !(ax + aw + pad < bx || ax > bx + bw + pad || ay + ah + pad < by || ay > by + bh + pad);

    const hitsDot = (lx, ly, tw, th) =>
        protectedDots.some((d) => d.px >= lx - 10 && d.px <= lx + tw + 10 && d.py >= ly - 10 && d.py <= ly + th + 10);

    for (let i = 0; i < labelTargets.length; i++) {
        const m = labelTargets[i];
        const { px, py } = toPx(m);
        const isSel = m.idx === sel.idx;
        const rawText = m.short_title;
        const text = compact && rawText.length > 16 ? rawText.slice(0, 15) + "…" : rawText;
        ctx.font = `${isSel ? "700" : "600"} ${compact ? "9.5px" : "10.5px"} -apple-system, BlinkMacSystemFont, sans-serif`;
        const tw = ctx.measureText(text).width + 12;
        const th = compact ? 16 : 18;

        const candidates = [];
        const radii = [14, 28, 44, 62];
        const angles = [Math.PI, -Math.PI * 0.75, Math.PI * 0.75, -Math.PI / 2, Math.PI / 2, -Math.PI / 4, Math.PI / 4, 0];
        for (const r of radii) {
            for (const ang of angles) {
                const cx = px + Math.cos(ang) * r - tw / 2;
                const cy = py + Math.sin(ang) * r - th / 2;
                const lx = Math.min(Math.max(cx, 8), Math.max(8, w - tw - 8));
                const ly = Math.min(Math.max(cy, 34), Math.max(34, h - th - 8));
                candidates.push({ lx, ly });
            }
        }
        for (let gy = 36; gy <= h - th - 10; gy += 20) {
            for (let gx = 10; gx <= w - tw - 10; gx += 22) {
                candidates.push({ lx: gx, ly: gy });
            }
        }

        const scoreSlot = (s) => {
            const mx = s.lx + tw / 2;
            const my = s.ly + th / 2;
            return (mx - px) ** 2 + (my - py) ** 2;
        };

        let valid = candidates.filter(
            (s) =>
                !placed.some((p) => rectsOverlap(s.lx, s.ly, tw, th, p.lx, p.ly, p.tw, p.th, 5)) &&
                !hitsDot(s.lx, s.ly, tw, th)
        );
        if (valid.length === 0) {
            valid = candidates.filter(
                (s) => !placed.some((p) => rectsOverlap(s.lx, s.ly, tw, th, p.lx, p.ly, p.tw, p.th, 4))
            );
        }
        valid.sort((a, b) => scoreSlot(a) - scoreSlot(b));
        const best = valid[0] || { lx: 8, ly: Math.min(h - th - 8, 34 + i * (th + 5)) };

        placed.push({ lx: best.lx, ly: best.ly, tw, th });
        // Hairline leader connecting point to label box
        const anchorX = best.lx + (best.lx + tw < px ? tw : best.lx > px ? 0 : tw / 2);
        const anchorY = best.ly + th / 2;
        ctx.strokeStyle = isSel ? "rgba(255,138,107,0.68)" : "rgba(229,231,235,0.34)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(anchorX, anchorY);
        ctx.stroke();

        ctx.fillStyle = "rgba(16,18,24,0.94)";
        ctx.beginPath();
        ctx.roundRect(best.lx, best.ly, tw, th, 5);
        ctx.fill();
        ctx.strokeStyle = isSel ? "rgba(255,90,54,0.65)" : "rgba(255,255,255,0.14)";
        ctx.stroke();
        ctx.fillStyle = isSel ? "#FF8A6B" : "#E5E7EB";
        ctx.textAlign = "left";
        ctx.fillText(text, best.lx + 6, best.ly + (compact ? 11.5 : 12.5));
    }
}

/* --- Panel & Sub-tab Updates --- */

function renderSubTabs() {
    els.subTabs.textContent = "";
    if (state.mode === "attention") {
        els.subLabel.textContent = "Persona";
        for (const p of state.data.personas) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "tab-btn" + (state.personaId === p.id ? " active" : "");
            btn.role = "tab";
            btn.ariaSelected = String(state.personaId === p.id);
            btn.textContent = p.label.split(" ")[0];
            btn.addEventListener("click", () => {
                state.personaId = p.id;
                state.history = [...p.history];
                state.targetIdx = p.default_target;
                renderAll();
            });
            els.subTabs.appendChild(btn);
        }
    } else if (state.mode === "crossing") {
        els.subLabel.textContent = "Model";
        const models = [
            { id: "wide_and_deep", label: "Wide&Deep" },
            { id: "pnn", label: "IPNN" },
            { id: "dcn_v2", label: "DCN-v2" },
        ];
        for (const m of models) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "tab-btn" + (state.crossModel === m.id ? " active" : "");
            btn.role = "tab";
            btn.ariaSelected = String(state.crossModel === m.id);
            btn.textContent = m.label;
            btn.addEventListener("click", () => {
                state.crossModel = m.id;
                renderAll();
            });
            els.subTabs.appendChild(btn);
        }
    } else {
        els.subLabel.textContent = "Genre";
        const genres = [
            { id: "all", label: "All" },
            { id: "Action", label: "Action" },
            { id: "Crime", label: "Crime" },
        ];
        for (const g of genres) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "tab-btn" + (state.latentFilter === g.id ? " active" : "");
            btn.role = "tab";
            btn.ariaSelected = String(state.latentFilter === g.id);
            btn.textContent = g.label;
            btn.addEventListener("click", () => {
                state.latentFilter = g.id;
                renderAll();
            });
            els.subTabs.appendChild(btn);
        }
    }
}

function renderScoreBars(container, rows) {
    container.textContent = "";
    for (const r of rows) {
        const div = document.createElement("div");
        div.className = "score-row";

        const name = document.createElement("span");
        name.className = "score-name";
        name.textContent = r.name;

        const track = document.createElement("div");
        track.className = "score-track";
        const fill = document.createElement("div");
        fill.className = "score-fill " + (r.tone || "");
        fill.style.width = `${Math.max(2, Math.min(100, r.pct))}%`;
        track.appendChild(fill);

        const val = document.createElement("span");
        val.className = "score-val";
        val.textContent = r.text;

        div.append(name, track, val);
        container.appendChild(div);
    }
}

function renderAttentionPanel() {
    const t0 = performance.now();
    const dinRes = runDinInference(state.history, state.targetIdx);
    const dienRes = runDienInference(state.history, state.targetIdx);
    const elapsedMs = performance.now() - t0;

    drawAttentionCanvas(dinRes, dienRes);

    const dienM = findMetric("DIEN");
    const dinM = findMetric("DIN");
    els.stageTitle.textContent = "DIN Attention vs. DIEN AUGRU Gate";
    els.pillLatency.textContent = `${elapsedMs.toFixed(2)} ms`;
    els.pillMetric.textContent = dienM ? `DIEN AUC ${dienM.auc.toFixed(3)}` : "DIEN";
    els.stageHint.textContent = "Tap chips below to edit sequence";
    els.stageLegend.innerHTML = `
        <span class="legend-item"><span class="legend-swatch" style="background:#FF5A36"></span>DIN |αₜ|</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#38BDF8"></span>DIEN u′ₜ</span>
    `;

    els.targetSelect.value = String(state.targetIdx);

    // 1-tap contrast buttons looking up real movie indices by title
    if (els.contrastChips) {
        els.contrastChips.textContent = "";
        const presets = [
            { label: "Comedy: Monty Python", match: "Monty Python" },
            { label: "Sci-Fi: Aliens", match: "Aliens (1986)" },
            { label: "Animation: Toy Story", match: "Toy Story" },
        ];
        for (const pr of presets) {
            const found = state.data.movies.find((m) => m.title.includes(pr.match));
            if (!found) continue;
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "contrast-btn" + (state.targetIdx === found.idx ? " active" : "");
            btn.textContent = pr.label;
            btn.addEventListener("click", () => {
                state.targetIdx = found.idx;
                renderAll();
            });
            els.contrastChips.appendChild(btn);
        }
    }

    // Show active history + target + iconic choices (no awkwardly clipped scroll row)
    els.historyChips.textContent = "";
    const histSet = new Set(state.history);
    const chipIdxs = [];
    const pushUnique = (idx) => {
        if (!chipIdxs.includes(idx) && state.data.movies[idx]) chipIdxs.push(idx);
    };
    state.history.forEach(pushUnique);
    pushUnique(state.targetIdx);
    for (let i = 0; i < state.data.movies.length && chipIdxs.length < 15; i++) pushUnique(i);
    const chipPool = chipIdxs.map((i) => state.data.movies[i]);
    for (const m of chipPool) {
        const b = document.createElement("button");
        b.type = "button";
        const isTarget = m.idx === state.targetIdx;
        const inHist = histSet.has(m.idx);
        b.className = "movie-chip" + (isTarget ? " is-target" : inHist ? " in-hist" : "");
        b.textContent = m.short_title;
        b.addEventListener("click", () => {
            if (isTarget) return;
            if (histSet.has(m.idx)) {
                state.history = state.history.filter((x) => x !== m.idx);
            } else if (state.history.length < 10) {
                state.history = [...state.history, m.idx];
            } else {
                state.history = [...state.history.slice(1), m.idx];
            }
            renderAll();
        });
        els.historyChips.appendChild(b);
    }

    // Grab tabular model comparison score at default profile for the same target movie
    const profOff = getProfileOffset(state.genderIdx, state.ageIdx, state.occIdx);
    const wdP = state.data.profile_scores.wide_and_deep[profOff + state.targetIdx];
    const pnnP = state.data.profile_scores.pnn[profOff + state.targetIdx];
    const dcnP = state.data.profile_scores.dcn_v2[profOff + state.targetIdx];

    renderScoreBars(els.attentionScores, [
        { name: "DIN", pct: dinRes.prob * 100, text: `${(dinRes.prob * 100).toFixed(1)}%`, tone: "accent" },
        { name: "DIEN", pct: dienRes.prob * 100, text: `${(dienRes.prob * 100).toFixed(1)}%`, tone: "teal" },
        { name: "DCN-v2", pct: dcnP * 100, text: `${(dcnP * 100).toFixed(1)}%`, tone: "" },
        { name: "IPNN", pct: pnnP * 100, text: `${(pnnP * 100).toFixed(1)}%`, tone: "indigo" },
        { name: "Wide&Deep", pct: wdP * 100, text: `${(wdP * 100).toFixed(1)}%`, tone: "" },
    ]);

    const target = state.data.movies[state.targetIdx];
    if (state.history.length > 0) {
        let bestDin = 0;
        let bestDien = 0;
        for (let t = 1; t < state.history.length; t++) {
            if (Math.abs(dinRes.attScores[t]) > Math.abs(dinRes.attScores[bestDin])) bestDin = t;
            if (dienRes.gateNorms[t] > dienRes.gateNorms[bestDien]) bestDien = t;
        }
        const mDin = state.data.movies[state.history[bestDin]];
        const mDien = state.data.movies[state.history[bestDien]];
        els.attentionReadout.innerHTML =
            `For <strong>${target.short_title}</strong> (${target.genre}), ` +
            `<strong>DIN</strong> attends strongest to <strong>${mDin.short_title}</strong> (step t${bestDin + 1}), ` +
            `while <strong>DIEN AUGRU</strong> opens its gate widest at <strong>${mDien.short_title}</strong> (step t${bestDien + 1}).` +
            (dinM && dienM ? ` Held-out AUC: DIN ${dinM.auc.toFixed(3)} vs DIEN ${dienM.auc.toFixed(3)}.` : "");
    } else {
        els.attentionReadout.textContent = "History empty (cold-start safe): add movies above to compare DIN and DIEN.";
    }
}

function renderCrossingPanel() {
    const t0 = performance.now();
    drawCrossingCanvas();
    const elapsedMs = performance.now() - t0;

    const modelNameMap = {
        wide_and_deep: "Wide & Deep",
        pnn: "PNN (IPNN)",
        dcn_v2: "DCN-v2",
    };
    const metric = findMetric(modelNameMap[state.crossModel]);
    els.stageTitle.textContent = `${modelNameMap[state.crossModel]} · 6×6 Field Interaction Matrix`;
    els.pillLatency.textContent = `${elapsedMs.toFixed(2)} ms`;
    els.pillMetric.textContent = metric ? `AUC ${metric.auc.toFixed(3)}` : "AUC --";
    els.stageHint.textContent = "Tap any heatmap cell to inspect normalized field-pair magnitude";
    els.stageLegend.innerHTML = `
        <span class="legend-item"><span class="legend-swatch" style="background:#1B1E2A"></span>Low</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#1E4DD8"></span>Mid</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#FF5A36"></span>Peak</span>
    `;

    const [r, c] = state.selectedCell;
    const fA = state.data.field_names[r];
    const fB = state.data.field_names[c];
    const val = state.data.cross_matrices[state.crossModel][r][c];
    els.crossReadout.innerHTML =
        `Selected pair <strong>${fA} × ${fB}</strong> in <strong>${modelNameMap[state.crossModel]}</strong>: ` +
        `normalized interaction strength <strong>${val.toFixed(3)}</strong> (scaled to matrix peak).`;

    els.crossGender.value = String(state.genderIdx);
    els.crossAge.value = String(state.ageIdx);
    els.crossOcc.value = String(state.occIdx);

    const profOff = getProfileOffset(state.genderIdx, state.ageIdx, state.occIdx);
    const scores = state.data.profile_scores[state.crossModel];
    const ranked = state.data.movies
        .map((m) => ({ movie: m, p: scores[profOff + m.idx] }))
        .sort((a, b) => b.p - a.p)
        .slice(0, 5);

    const opts = state.data.profile_options;
    els.crossRankLabel.textContent =
        `Top-5 Ranked (${opts.genders[state.genderIdx].label} · ${opts.ages[state.ageIdx].label} · ${opts.occupations[state.occIdx].label})`;

    els.crossTop5.textContent = "";
    ranked.forEach((item, idx) => {
        const row = document.createElement("div");
        row.className = "rank-item";
        const left = document.createElement("div");
        left.className = "rank-item-left";
        const num = document.createElement("span");
        num.className = "rank-num";
        num.textContent = `#${idx + 1}`;
        const title = document.createElement("span");
        title.className = "rank-title";
        title.textContent = item.movie.short_title;
        const genre = document.createElement("span");
        genre.className = "rank-genre";
        genre.textContent = item.movie.genre;
        left.append(num, title, genre);

        const sc = document.createElement("span");
        sc.className = "rank-score";
        sc.textContent = `${(item.p * 100).toFixed(1)}%`;
        row.append(left, sc);
        els.crossTop5.appendChild(row);
    });
}

function renderLatentPanel() {
    const t0 = performance.now();
    const neighbors = getNeighbors(state.selectedMovieIdx, 5);
    drawLatentCanvas(neighbors);
    const elapsedMs = performance.now() - t0;

    const iAuto = findMetric("I-AutoRec");
    const m = state.data.movies[state.selectedMovieIdx];
    els.stageTitle.textContent = "Learned Movie Embeddings & Nearest Neighbors";
    els.pillLatency.textContent = `${elapsedMs.toFixed(2)} ms`;
    els.pillMetric.textContent = iAuto ? `I-AutoRec RMSE ${iAuto.rmse.toFixed(3)}` : "RMSE --";
    els.stageHint.textContent = "Tap any plotted movie dot to inspect its cosine neighbors";
    els.stageLegend.innerHTML = `
        <span class="legend-item"><span class="legend-swatch" style="background:#60A5FA"></span>Action</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#F59E0B"></span>Animation</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#FF5A36"></span>Crime / Selected</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#2DD4BF"></span>Comedy</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#A78BFA"></span>Drama</span>
    `;

    els.latentSelect.value = String(state.selectedMovieIdx);
    els.latentReadout.innerHTML =
        `<strong>${m.title}</strong> · Primary genre: <strong>${m.genre}</strong> · ` +
        `MovieLens mean: <strong>${m.avg_rating.toFixed(2)}★</strong> (${m.num_ratings} ratings).`;

    els.latentNeighbors.textContent = "";
    neighbors.forEach((n, idx) => {
        const row = document.createElement("div");
        row.className = "rank-item";
        row.style.cursor = "pointer";
        row.addEventListener("click", () => {
            state.selectedMovieIdx = n.movie.idx;
            renderAll();
        });
        const left = document.createElement("div");
        left.className = "rank-item-left";
        const num = document.createElement("span");
        num.className = "rank-num";
        num.textContent = `#${idx + 1}`;
        const title = document.createElement("span");
        title.className = "rank-title";
        title.textContent = n.movie.short_title;
        const genre = document.createElement("span");
        genre.className = "rank-genre";
        genre.textContent = n.movie.genre;
        left.append(num, title, genre);

        const sc = document.createElement("span");
        sc.className = "rank-score";
        sc.textContent = n.sim.toFixed(3);
        row.append(left, sc);
        els.latentNeighbors.appendChild(row);
    });

    renderScoreBars(els.autorecBars, [
        { name: "Actual Avg", pct: (m.avg_rating / 5) * 100, text: `${m.avg_rating.toFixed(2)}★`, tone: "teal" },
        { name: "I-AutoRec", pct: (m.i_autorec_mean / 5) * 100, text: `${m.i_autorec_mean.toFixed(2)}★`, tone: "accent" },
        { name: "U-AutoRec", pct: (m.u_autorec_mean / 5) * 100, text: `${m.u_autorec_mean.toFixed(2)}★`, tone: "indigo" },
    ]);
}

function renderBenchmarkTables() {
    const meta = state.data.meta;
    els.benchSubtitle.textContent =
        `Measured on ${meta.dataset} (${meta.num_users.toLocaleString()} users, ${meta.num_items.toLocaleString()} items, ` +
        `${meta.num_ratings.toLocaleString()} ratings · ${meta.ranking_users} leave-one-out ranking users, 99 negatives each).`;

    const ratingRows = state.data.benchmarks.filter((m) => m.task === "rating");
    const bestRmse = Math.min(...ratingRows.map((m) => m.rmse));
    els.benchRatingBody.textContent = "";
    for (const r of ratingRows) {
        const tr = document.createElement("tr");
        if (Math.abs(r.rmse - bestRmse) < 1e-6) tr.className = "highlight";
        tr.innerHTML = `
            <td><strong>${r.model}</strong></td>
            <td class="num">${r.rmse.toFixed(4)}</td>
            <td class="num">${r.mae.toFixed(4)}</td>
            <td class="num">${r.params.toLocaleString()}</td>
            <td class="num">${r.infer_ms.toFixed(1)}</td>
        `;
        els.benchRatingBody.appendChild(tr);
    }

    const ctrRows = state.data.benchmarks.filter((m) => m.task === "ctr");
    const bestAuc = Math.max(...ctrRows.map((m) => m.auc));
    els.benchCtrBody.textContent = "";
    for (const r of ctrRows) {
        const tr = document.createElement("tr");
        if (Math.abs(r.auc - bestAuc) < 1e-6) tr.className = "highlight";
        tr.innerHTML = `
            <td><strong>${r.model}</strong></td>
            <td class="num">${r.auc.toFixed(4)}</td>
            <td class="num">${r.logloss.toFixed(4)}</td>
            <td class="num">${r.hr10.toFixed(4)}</td>
            <td class="num">${r.ndcg10.toFixed(4)}</td>
            <td class="num">${r.params.toLocaleString()}</td>
        `;
        els.benchCtrBody.appendChild(tr);
    }
}

function renderAll() {
    if (!state.data) return;
    renderSubTabs();

    if (els.intuitionBanner) {
        const copy = {
            attention:
                `<strong>Why order matters:</strong> When a viewer's taste drifts from Sci-Fi to Comedy, which past movies predict their next pick? ` +
                `<span class="cue-orange">Orange bars (DIN)</span> score similarity regardless of order; ` +
                `<span class="cue-cyan">Cyan bars (DIEN)</span> track time, opening wider on recent tastes.`,
            crossing:
                `<strong>Why combinations matter:</strong> Age alone or Genre alone misses Age × Genre preferences. ` +
                `Brighter cells show which feature pairs the model multiplies together—change the viewer profile to watch Top-5 picks shift.`,
            latent:
                `<strong>Geometry of taste:</strong> None of these models read plot summaries—only who rated what. ` +
                `Yet movies loved by similar viewers pull together into natural genre neighborhoods.`,
        };
        els.intuitionBanner.innerHTML = copy[state.mode] || copy.attention;
    }

    els.panelAttention.hidden = state.mode !== "attention";
    els.panelCrossing.hidden = state.mode !== "crossing";
    els.panelLatent.hidden = state.mode !== "latent";

    if (state.mode === "attention") {
        renderAttentionPanel();
    } else if (state.mode === "crossing") {
        renderCrossingPanel();
    } else {
        renderLatentPanel();
    }
}

function populateSelects() {
    els.targetSelect.textContent = "";
    els.latentSelect.textContent = "";
    for (const m of state.data.movies) {
        const o1 = document.createElement("option");
        o1.value = String(m.idx);
        o1.textContent = `${m.short_title} (${m.genre}, ${m.year})`;
        els.targetSelect.appendChild(o1);
        els.latentSelect.appendChild(o1.cloneNode(true));
    }

    const fillProfile = (el, items) => {
        el.textContent = "";
        items.forEach((it, idx) => {
            const opt = document.createElement("option");
            opt.value = String(idx);
            opt.textContent = it.label;
            el.appendChild(opt);
        });
    };
    fillProfile(els.crossGender, state.data.profile_options.genders);
    fillProfile(els.crossAge, state.data.profile_options.ages);
    fillProfile(els.crossOcc, state.data.profile_options.occupations);
}

function wireEvents() {
    for (const btn of els.modeTabs.querySelectorAll(".tab-btn")) {
        btn.addEventListener("click", () => {
            state.mode = btn.dataset.mode;
            for (const other of els.modeTabs.querySelectorAll(".tab-btn")) {
                const active = other === btn;
                other.classList.toggle("active", active);
                other.ariaSelected = String(active);
            }
            renderAll();
        });
    }

    els.targetSelect.addEventListener("change", () => {
        state.targetIdx = Number(els.targetSelect.value);
        renderAll();
    });
    els.latentSelect.addEventListener("change", () => {
        state.selectedMovieIdx = Number(els.latentSelect.value);
        renderAll();
    });
    els.crossGender.addEventListener("change", () => {
        state.genderIdx = Number(els.crossGender.value);
        renderAll();
    });
    els.crossAge.addEventListener("change", () => {
        state.ageIdx = Number(els.crossAge.value);
        renderAll();
    });
    els.crossOcc.addEventListener("change", () => {
        state.occIdx = Number(els.crossOcc.value);
        renderAll();
    });

    els.canvas.addEventListener("click", (ev) => {
        if (!state.data) return;
        const rect = els.canvas.getBoundingClientRect();
        const x = ev.clientX - rect.left;
        const y = ev.clientY - rect.top;

        if (state.mode === "crossing" && state.matrixRect) {
            const mr = state.matrixRect;
            if (x >= mr.x && x <= mr.x + mr.size && y >= mr.y && y <= mr.y + mr.size) {
                const c = Math.min(mr.n - 1, Math.floor((x - mr.x) / mr.cell));
                const r = Math.min(mr.n - 1, Math.floor((y - mr.y) / mr.cell));
                state.selectedCell = [r, c];
                renderAll();
            }
        } else if (state.mode === "latent" && state.pointPositions.length > 0) {
            let best = null;
            let bestD2 = 22 * 22;
            for (const p of state.pointPositions) {
                const d2 = (x - p.px) ** 2 + (y - p.py) ** 2;
                if (d2 < bestD2) {
                    bestD2 = d2;
                    best = p.idx;
                }
            }
            if (best !== null) {
                state.selectedMovieIdx = best;
                renderAll();
            }
        }
    });

    let resizeTimer = null;
    window.addEventListener("resize", () => {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(renderAll, 90);
    });
}

async function init() {
    wireEvents();
    try {
        const res = await fetch(DATA_URL);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        state.data = await res.json();

        const defaultPersona =
            state.data.personas.find((p) => p.id === "drift") || state.data.personas[0];
        state.personaId = defaultPersona.id;
        state.history = [...defaultPersona.history];
        state.targetIdx = defaultPersona.default_target;
        state.selectedMovieIdx = 0;

        populateSelects();
        renderBenchmarkTables();

        els.status.textContent = `${state.data.meta.dataset} ready`;
        els.status.className = "status-badge";
        renderAll();
    } catch (err) {
        els.status.textContent = "Failed to load weights";
        els.status.className = "status-badge error";
        els.attentionReadout.textContent = `Could not load ${DATA_URL}: ${err.message}`;
    }
}

init();
