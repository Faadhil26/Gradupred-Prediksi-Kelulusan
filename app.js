/* ==========================================================================
   GraduPred — Prediksi Kelulusan Siswa (Client-Side ML Engine & Dashboard)
   Zero external dependencies. Real ML trained live on the active dataset:
   1. Logistic Regression (L2-regularized Gradient Descent)
   2. Gaussian Naive Bayes
   3. K-Nearest Neighbors (Distance-Weighted Euclidean KNN)
   ========================================================================== */

(() => {
  "use strict";

  const FEATURES = [
    { key: "nilai_rata_rata", label: "Nilai Rata-Rata Rapor", short: "Rata-Rata", type: "num", unit: "", max: 100 },
    { key: "nilai_ujian_akhir", label: "Nilai Ujian / Tryout", short: "Nilai Ujian", type: "num", unit: "", max: 100 },
    { key: "kehadiran_persen", label: "Persentase Kehadiran", short: "Kehadiran", type: "num", unit: "%", max: 100 },
    { key: "jam_belajar_per_minggu", label: "Jam Belajar / Minggu", short: "Jam Belajar", type: "num", unit: " jam", max: 35 },
    { key: "tugas_selesai_persen", label: "Penyelesaian Tugas", short: "Tugas Selesai", type: "num", unit: "%", max: 100 },
    { key: "jumlah_absen_alpha", label: "Jumlah Absen Alpha", short: "Absen Alpha", type: "num", unit: " hari", max: 20 },
    { key: "ekstrakurikuler", label: "Ekstrakurikuler", short: "Ekskul", type: "cat_eks", unit: "", max: 1 },
    { key: "dukungan_orang_tua", label: "Dukungan Orang Tua", short: "Dukungan Ortu", type: "cat_duk", unit: "", max: 2 },
  ];

  const MODEL_META = {
    logreg: { name: "Logistic Regression", short: "LogReg", desc: "Regresi Logistik terstandar dengan regularisasi L2" },
    nb: { name: "Gaussian Naive Bayes", short: "Naive Bayes", desc: "Klasifikasi probabilistik berbasis distribusi normal" },
    knn: { name: "K-Nearest Neighbors", short: "KNN", desc: "Klasifikasi berbasis jarak Euclidean terbobot" },
    dt: { name: "Decision Tree", short: "Decision Tree", desc: "Pohon keputusan scikit-learn dari Google Colab" },
    rf: { name: "Random Forest", short: "Random Forest", desc: "Ensemble 200 pohon keputusan dari Google Colab" },
  };

  const COLAB_KEY = "gradupred_colab_v1";
  const COLAB_API_SNIPPET = `# Tempel dan jalankan di Google Colab setelah melatih model (Sel 5)
!pip install -q flask flask-cors
import os, re, subprocess, threading, time
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app, resources={r'/*': {'origins': '*'}})

@app.route('/health')
def health():
    return jsonify({'status':'ok','source':'google-colab','notebook':NOTEBOOK_NAME,'owner':NOTEBOOK_OWNER,'dataset_file':CSV_FILE,'total_rows':int(len(df)),'train_count':int(len(X_train)),'test_count':int(len(X_test)),'trained_at':TRAINED_AT,'best_model':best_model_key,'best_model_name':MODEL_NAMES[best_model_key],'best_accuracy':metrics[best_model_key]['accuracy'],'best_f1':metrics[best_model_key]['f1']})

@app.route('/metrics')
def get_metrics():
    return jsonify({'best_model':best_model_key,'train_count':int(len(X_train)),'test_count':int(len(X_test)),'metrics':metrics,'importance':importance})

@app.route('/predict', methods=['POST'])
def predict_api():
    body = request.get_json(force=True) or {}
    return jsonify(predict_one_record(body.get('student', body), body.get('model', 'best')))

@app.route('/predict-batch', methods=['POST'])
def predict_batch_api():
    body = request.get_json(force=True) or {}
    return jsonify({'results': [predict_one_record(r, body.get('model', 'best')) for r in body.get('students', [])]})

threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000, use_reloader=False), daemon=True).start()
time.sleep(1.5)
if not os.path.exists('cloudflared'):
    !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
    !chmod +x cloudflared
proc = subprocess.Popen(['./cloudflared', 'tunnel', '--url', 'http://127.0.0.1:5000', '--no-autoupdate'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for _ in range(40):
    line = proc.stdout.readline()
    m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', line)
    if m:
        print('TEMPEL URL INI KE GRADUPRED:', m.group(0))
        threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()
        break`;

  const PRESETS = {
    strong: {
      nama: "Alya Putri", kelas: "XII IPA 1",
      nilai_rata_rata: 88.5, nilai_ujian_akhir: 90, kehadiran_persen: 96,
      tugas_selesai_persen: 95, jam_belajar_per_minggu: 21, jumlah_absen_alpha: 0,
      ekstrakurikuler: "Ya", dukungan_orang_tua: "Tinggi",
    },
    borderline: {
      nama: "Bima Saputra", kelas: "XII IPS 1",
      nilai_rata_rata: 71, nilai_ujian_akhir: 69, kehadiran_persen: 79,
      tugas_selesai_persen: 74, jam_belajar_per_minggu: 10, jumlah_absen_alpha: 4,
      ekstrakurikuler: "Tidak", dukungan_orang_tua: "Sedang",
    },
    risk: {
      nama: "Rian Kurniawan", kelas: "XII IPS 2",
      nilai_rata_rata: 56, nilai_ujian_akhir: 54, kehadiran_persen: 63,
      tugas_selesai_persen: 50, jam_belajar_per_minggu: 5, jumlah_absen_alpha: 10,
      ekstrakurikuler: "Tidak", dukungan_orang_tua: "Rendah",
    },
  };

  const HISTORY_KEY = "gradupred_history_v1";

  const state = {
    datasetName: "Dataset Demo",
    dataset: [],
    trainRatio: 0.8,
    seed: 42,
    knnK: 7,
    models: null,
    selectedEvalModel: "logreg",
    bestModelKey: "logreg",
    // Dataset explorer state
    page: 1,
    pageSize: 10,
    sortKey: "id_siswa",
    sortDir: "asc",
    // Batch results
    batchResults: [],
    // Scatter points for hover hit-testing
    scatterPoints: [],
    // History
    history: [],
    // Google Colab integration
    colab: {
      mode: "local", // "local" | "json" | "live"
      url: "",
      useLiveForPredict: true,
      health: null,
      liveMetrics: null,
      jsonModel: null,
      latencyMs: null,
    },
  };

  /* -------------------- Utilities -------------------- */
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function shuffle(arr, rng) {
    const out = arr.slice();
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  }

  function sigmoid(z) {
    if (z >= 0) {
      const e = Math.exp(-z);
      return 1 / (1 + e);
    }
    const e = Math.exp(z);
    return e / (1 + e);
  }

  function fmtPct(v, digits = 1) {
    return `${(v * 100).toFixed(digits)}%`;
  }

  function toast(message, type = "default") {
    const container = $("#toastContainer");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, 3200);
  }

  function encodeStatus(s) {
    const norm = String(s ?? "").trim().toLowerCase();
    if (["lulus", "1", "ya", "yes", "pass", "graduated", "true"].includes(norm)) return 1;
    if (["tidak lulus", "tidak", "0", "no", "fail", "not graduated", "false"].includes(norm)) return 0;
    return null;
  }

  function encodeRow(row) {
    return FEATURES.map((f) => {
      const val = row[f.key];
      if (f.type === "cat_eks") {
        const s = String(val ?? "").trim().toLowerCase();
        return ["ya", "yes", "1", "aktif", "true"].includes(s) ? 1 : 0;
      }
      if (f.type === "cat_duk") {
        const s = String(val ?? "").trim().toLowerCase();
        if (s === "tinggi" || s === "high" || s === "2") return 2;
        if (s === "sedang" || s === "medium" || s === "cukup" || s === "1") return 1;
        return 0;
      }
      const n = Number(val);
      return Number.isFinite(n) ? n : 0;
    });
  }

  function normalizeStudentRow(raw, idx = 0) {
    const statusBin = raw.status_kelulusan !== undefined ? encodeStatus(raw.status_kelulusan) : null;
    const statusLabel = statusBin === 1 ? "Lulus" : statusBin === 0 ? "Tidak Lulus" : null;
    const eksRaw = String(raw.ekstrakurikuler ?? "Tidak").trim().toLowerCase();
    const dukRaw = String(raw.dukungan_orang_tua ?? "Sedang").trim().toLowerCase();
    let dukLabel = "Sedang";
    if (["tinggi", "high", "2"].includes(dukRaw)) dukLabel = "Tinggi";
    else if (["rendah", "low", "0"].includes(dukRaw)) dukLabel = "Rendah";

    return {
      id_siswa: String(raw.id_siswa || `S${String(idx + 1).padStart(3, "0")}`).trim(),
      nama_siswa: String(raw.nama_siswa || `Siswa ${idx + 1}`).trim(),
      kelas: String(raw.kelas || "-").trim(),
      jenis_kelamin: String(raw.jenis_kelamin || "-").trim(),
      nilai_rata_rata: Number(raw.nilai_rata_rata),
      nilai_ujian_akhir: Number(raw.nilai_ujian_akhir),
      kehadiran_persen: Number(raw.kehadiran_persen),
      jam_belajar_per_minggu: Number(raw.jam_belajar_per_minggu),
      tugas_selesai_persen: Number(raw.tugas_selesai_persen),
      jumlah_absen_alpha: Number(raw.jumlah_absen_alpha),
      ekstrakurikuler: ["ya", "yes", "1", "aktif", "true"].includes(eksRaw) ? "Ya" : "Tidak",
      dukungan_orang_tua: dukLabel,
      status_kelulusan: statusLabel,
    };
  }

  /* -------------------- ML Engine -------------------- */
  function fitScaler(X) {
    const d = X[0].length;
    const mean = new Array(d).fill(0);
    const std = new Array(d).fill(0);
    for (const row of X) {
      for (let j = 0; j < d; j++) mean[j] += row[j];
    }
    for (let j = 0; j < d; j++) mean[j] /= X.length;
    for (const row of X) {
      for (let j = 0; j < d; j++) std[j] += (row[j] - mean[j]) ** 2;
    }
    for (let j = 0; j < d; j++) {
      std[j] = Math.sqrt(std[j] / X.length) || 1;
    }
    return { mean, std };
  }

  function transform(X, scaler) {
    return X.map((row) => row.map((v, j) => (v - scaler.mean[j]) / scaler.std[j]));
  }

  function stratifiedSplit(dataset, trainRatio, seed) {
    const rng = mulberry32(seed);
    const pos = shuffle(dataset.filter((r) => r.status_kelulusan === "Lulus"), rng);
    const neg = shuffle(dataset.filter((r) => r.status_kelulusan === "Tidak Lulus"), rng);

    const posTrainN = Math.max(1, Math.min(pos.length - 1, Math.round(pos.length * trainRatio)));
    const negTrainN = Math.max(1, Math.min(neg.length - 1, Math.round(neg.length * trainRatio)));

    const train = shuffle(pos.slice(0, posTrainN).concat(neg.slice(0, negTrainN)), rng);
    const test = shuffle(pos.slice(posTrainN).concat(neg.slice(negTrainN)), rng);
    return { train, test };
  }

  function trainLogReg(Xs, y) {
    const n = Xs.length;
    const d = Xs[0].length;
    const w = new Array(d).fill(0);
    let b = 0;
    const lr = 0.25;
    const l2 = 0.08;
    const epochs = 550;

    for (let e = 0; e < epochs; e++) {
      const gradW = new Array(d).fill(0);
      let gradB = 0;
      for (let i = 0; i < n; i++) {
        let z = b;
        const xi = Xs[i];
        for (let j = 0; j < d; j++) z += w[j] * xi[j];
        const err = sigmoid(z) - y[i];
        gradB += err;
        for (let j = 0; j < d; j++) gradW[j] += err * xi[j];
      }
      b -= (lr * gradB) / n;
      for (let j = 0; j < d; j++) {
        w[j] -= lr * (gradW[j] / n + (l2 * w[j]) / n);
      }
    }

    return {
      weights: w,
      bias: b,
      predictProba(xs) {
        let z = b;
        for (let j = 0; j < d; j++) z += w[j] * xs[j];
        return sigmoid(z);
      },
    };
  }

  function trainNaiveBayes(Xs, y) {
    const d = Xs[0].length;
    const stats = [0, 1].map((cls) => {
      const rows = Xs.filter((_, i) => y[i] === cls);
      const mean = new Array(d).fill(0);
      const varr = new Array(d).fill(0);
      for (const r of rows) {
        for (let j = 0; j < d; j++) mean[j] += r[j];
      }
      for (let j = 0; j < d; j++) mean[j] /= Math.max(1, rows.length);
      for (const r of rows) {
        for (let j = 0; j < d; j++) varr[j] += (r[j] - mean[j]) ** 2;
      }
      for (let j = 0; j < d; j++) {
        varr[j] = varr[j] / Math.max(1, rows.length) + 1e-3;
      }
      return { prior: rows.length / Xs.length, mean, varr };
    });

    return {
      stats,
      predictProba(xs) {
        const logs = [0, 1].map((cls) => {
          const st = stats[cls];
          let lp = Math.log(Math.max(st.prior, 1e-9));
          for (let j = 0; j < d; j++) {
            const diff = xs[j] - st.mean[j];
            lp += -0.5 * (Math.log(2 * Math.PI * st.varr[j]) + (diff * diff) / st.varr[j]);
          }
          return lp;
        });
        const m = Math.max(logs[0], logs[1]);
        const e0 = Math.exp(logs[0] - m);
        const e1 = Math.exp(logs[1] - m);
        return e1 / (e0 + e1);
      },
    };
  }

  function trainKNN(Xs, y, k) {
    const kUse = Math.max(1, Math.min(k, Xs.length));
    return {
      k: kUse,
      predictProba(xs) {
        const dists = Xs.map((row, idx) => {
          let sum = 0;
          for (let j = 0; j < xs.length; j++) {
            const diff = row[j] - xs[j];
            sum += diff * diff;
          }
          return { d: Math.sqrt(sum), y: y[idx] };
        });
        dists.sort((a, b) => a.d - b.d);
        let posW = 0;
        let totW = 0;
        for (let i = 0; i < kUse; i++) {
          const weight = 1 / (dists[i].d + 0.15);
          posW += weight * dists[i].y;
          totW += weight;
        }
        return totW > 0 ? posW / totW : 0.5;
      },
    };
  }

  function evaluate(model, XtestS, yTest) {
    let tp = 0, tn = 0, fp = 0, fn = 0;
    for (let i = 0; i < XtestS.length; i++) {
      const p = model.predictProba(XtestS[i]);
      const pred = p >= 0.5 ? 1 : 0;
      const act = yTest[i];
      if (pred === 1 && act === 1) tp++;
      else if (pred === 0 && act === 0) tn++;
      else if (pred === 1 && act === 0) fp++;
      else fn++;
    }
    const total = Math.max(1, tp + tn + fp + fn);
    const accuracy = (tp + tn) / total;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return { accuracy, precision, recall, f1, tp, tn, fp, fn, total };
  }

  function trainAllModels() {
    const valid = state.dataset.filter((r) => r.status_kelulusan === "Lulus" || r.status_kelulusan === "Tidak Lulus");
    const { train, test } = stratifiedSplit(valid, state.trainRatio, state.seed);
    const Xtrain = train.map(encodeRow);
    const yTrain = train.map((r) => (r.status_kelulusan === "Lulus" ? 1 : 0));
    const Xtest = test.map(encodeRow);
    const yTest = test.map((r) => (r.status_kelulusan === "Lulus" ? 1 : 0));

    const scaler = fitScaler(Xtrain);
    const XtrainS = transform(Xtrain, scaler);
    const XtestS = transform(Xtest, scaler);

    const logreg = trainLogReg(XtrainS, yTrain);
    const nb = trainNaiveBayes(XtrainS, yTrain);
    const knn = trainKNN(XtrainS, yTrain, state.knnK);

    const metrics = {
      logreg: evaluate(logreg, XtestS, yTest),
      nb: evaluate(nb, XtestS, yTest),
      knn: evaluate(knn, XtestS, yTest),
    };

    // Determine best model by F1-score, tie-broken by accuracy
    const keys = ["logreg", "nb", "knn"];
    keys.sort((a, b) => metrics[b].f1 - metrics[a].f1 || metrics[b].accuracy - metrics[a].accuracy);
    state.bestModelKey = keys[0];

    // Normalized feature importance from |LogReg weights|
    const absSum = logreg.weights.reduce((s, w) => s + Math.abs(w), 0) || 1;
    const importance = FEATURES.map((f, idx) => ({
      ...f,
      weight: logreg.weights[idx],
      importance: Math.abs(logreg.weights[idx]) / absSum,
    })).sort((a, b) => b.importance - a.importance);

    state.models = {
      scaler,
      trainCount: train.length,
      testCount: test.length,
      clf: { logreg, nb, knn },
      metrics,
      importance,
    };
  }

  function predictStudent(studentObj, preferredKey = "best") {
    // If model_colab.json is active (and not in live mode), use the Colab scikit-learn LogReg weights
    if (state.colab.mode === "json" && state.colab.jsonModel) {
      const jm = state.colab.jsonModel;
      const xRaw = encodeRow(studentObj);
      const xs = xRaw.map((v, j) => (v - jm.scaler.mean[j]) / (jm.scaler.std[j] || 1));
      let z = jm.logreg.bias;
      for (let j = 0; j < jm.logreg.weights.length; j++) z += jm.logreg.weights[j] * xs[j];
      const probLR = sigmoid(z);
      const label = probLR >= 0.5 ? "Lulus" : "Tidak Lulus";
      const risk = probLR < 0.45 ? "Tinggi" : probLR < 0.72 ? "Sedang" : "Rendah";
      const contribs = FEATURES.map((f, idx) => ({
        label: f.short,
        key: f.key,
        val: studentObj[f.key],
        impact: jm.logreg.weights[idx] * xs[idx],
      })).sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
      return {
        modelKey: "logreg",
        prob: probLR,
        label,
        risk,
        probs: { logreg: probLR },
        voteKeys: ["logreg"],
        sourceLabel: "Colab JSON",
        contribs,
      };
    }

    const xRaw = encodeRow(studentObj);
    const xs = transform([xRaw], state.models.scaler)[0];
    const probs = {
      logreg: state.models.clf.logreg.predictProba(xs),
      nb: state.models.clf.nb.predictProba(xs),
      knn: state.models.clf.knn.predictProba(xs),
    };
    const modelKey = preferredKey === "best" || !probs[preferredKey] ? state.bestModelKey : preferredKey;
    const prob = probs[modelKey];
    const label = prob >= 0.5 ? "Lulus" : "Tidak Lulus";
    let risk = "Rendah";
    if (prob < 0.45) risk = "Tinggi";
    else if (prob < 0.72) risk = "Sedang";

    // Per-student contribution breakdown using LogReg standardized weights
    const contribs = FEATURES.map((f, idx) => ({
      label: f.short,
      key: f.key,
      val: studentObj[f.key],
      impact: state.models.clf.logreg.weights[idx] * xs[idx],
    })).sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));

    return { modelKey, prob, label, risk, probs, voteKeys: ["logreg", "nb", "knn"], sourceLabel: "Lokal", contribs };
  }

  function getActiveMetricsBundle() {
    if (state.colab.mode === "live" && state.colab.liveMetrics) {
      const lm = state.colab.liveMetrics;
      const keys = Object.keys(lm.metrics || {});
      return {
        source: "live",
        sourceTitle: `Colab Live API (${state.colab.health?.owner || "Google Colab"})`,
        keys: keys.length ? keys : ["logreg", "dt", "rf"],
        metrics: lm.metrics,
        importance: lm.importance || state.models.importance,
        bestModelKey: lm.best_model || keys[0] || "rf",
        trainCount: lm.train_count ?? state.models.trainCount,
        testCount: lm.test_count ?? state.models.testCount,
      };
    }
    if (state.colab.mode === "json" && state.colab.jsonModel) {
      const jm = state.colab.jsonModel;
      const keys = Object.keys(jm.metrics || {});
      return {
        source: "json",
        sourceTitle: `model_colab.json (${jm.owner || "Google Colab"})`,
        keys: keys.length ? keys : ["logreg", "dt", "rf"],
        metrics: jm.metrics,
        importance: jm.importance || state.models.importance,
        bestModelKey: jm.best_model || keys[0] || "rf",
        trainCount: jm.train_count ?? state.models.trainCount,
        testCount: jm.test_count ?? state.models.testCount,
      };
    }
    return {
      source: "local",
      sourceTitle: "Model Lokal (Browser)",
      keys: ["logreg", "nb", "knn"],
      metrics: state.models.metrics,
      importance: state.models.importance,
      bestModelKey: state.bestModelKey,
      trainCount: state.models.trainCount,
      testCount: state.models.testCount,
    };
  }

  function buildRecommendations(s, prob) {
    const recs = [];
    if (s.nilai_rata_rata < 72) {
      recs.push("Ikuti bimbingan belajar terfokus pada mata pelajaran dengan nilai di bawah KKM.");
    }
    if (s.nilai_ujian_akhir < 70) {
      recs.push("Perbanyak latihan soal tryout secara berkala untuk meningkatkan kesiapan ujian.");
    }
    if (s.kehadiran_persen < 82) {
      recs.push("Tingkatkan kedisiplinan kehadiran minimal di atas 85% dan koordinasikan dengan wali kelas.");
    }
    if (s.tugas_selesai_persen < 78) {
      recs.push("Buat jadwal mingguan untuk menuntaskan tugas yang tertunda agar nilai portofolio naik.");
    }
    if (s.jumlah_absen_alpha >= 4) {
      recs.push("Kurangi absen tanpa keterangan (alpha) melalui pendampingan guru BK dan orang tua.");
    }
    if (s.jam_belajar_per_minggu < 10) {
      recs.push("Tambah durasi belajar mandiri menjadi minimal 12–15 jam per minggu secara konsisten.");
    }
    if (s.dukungan_orang_tua === "Rendah") {
      recs.push("Libatkan orang tua dalam pertemuan berkala untuk memantau perkembangan belajar di rumah.");
    }
    if (recs.length === 0) {
      recs.push(
        prob >= 0.85
          ? "Pertahankan konsistensi belajar, kehadiran, dan penyelesaian tugas hingga ujian akhir."
          : "Pantau perkembangan nilai tryout berikutnya agar peluang kelulusan semakin aman."
      );
    }
    return recs.slice(0, 4);
  }

  /* -------------------- CSV Parser & Exporter -------------------- */
  function parseCSV(text) {
    const rows = [];
    let cur = [];
    let field = "";
    let inQuotes = false;
    const clean = text.replace(/^\uFEFF/, "");

    for (let i = 0; i < clean.length; i++) {
      const ch = clean[i];
      const next = clean[i + 1];
      if (inQuotes) {
        if (ch === '"' && next === '"') {
          field += '"';
          i++;
        } else if (ch === '"') {
          inQuotes = false;
        } else {
          field += ch;
        }
      } else {
        if (ch === '"') inQuotes = true;
        else if (ch === ",") {
          cur.push(field.trim());
          field = "";
        } else if (ch === "\n" || ch === "\r") {
          if (ch === "\r" && next === "\n") i++;
          cur.push(field.trim());
          if (cur.some((c) => c !== "")) rows.push(cur);
          cur = [];
          field = "";
        } else {
          field += ch;
        }
      }
    }
    cur.push(field.trim());
    if (cur.some((c) => c !== "")) rows.push(cur);
    if (rows.length < 2) return [];

    const headers = rows[0].map((h) => h.trim().toLowerCase());
    return rows.slice(1).map((cols) => {
      const obj = {};
      headers.forEach((h, idx) => {
        obj[h] = cols[idx] ?? "";
      });
      return obj;
    });
  }

  function toCSV(rows, headers) {
    const escapeCell = (v) => {
      const s = String(v ?? "");
      if (/[",\n\r]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
      return s;
    };
    const lines = [headers.join(",")];
    for (const r of rows) {
      lines.push(headers.map((h) => escapeCell(r[h])).join(","));
    }
    return lines.join("\n");
  }

  function downloadFile(filename, content, mime = "text/csv;charset=utf-8;") {
    const blob = new Blob(["\uFEFF" + content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  /* -------------------- Rendering: Dashboard -------------------- */
  function renderDashboard() {
    const ds = state.dataset;
    const total = ds.length;
    const lulus = ds.filter((r) => r.status_kelulusan === "Lulus").length;
    const tidak = total - lulus;
    const passRate = total ? (lulus / total) * 100 : 0;

    const bundle = getActiveMetricsBundle();
    const bestKey = bundle.bestModelKey;
    const bestMetrics = bundle.metrics[bestKey] || state.models.metrics[state.bestModelKey];
    const topImp = bundle.importance[0] || state.models.importance[0];

    $("#kpiTotal").textContent = total;
    $("#kpiSplit").textContent = `${bundle.trainCount} latih · ${bundle.testCount} uji`;
    $("#kpiPassRate").textContent = `${passRate.toFixed(1)}%`;
    $("#kpiPassCount").textContent = `${lulus} lulus · ${tidak} tidak lulus`;
    $("#kpiBestAcc").textContent = fmtPct(bestMetrics.accuracy);
    $("#kpiBestModelName").textContent = `${(MODEL_META[bestKey]?.name || bestKey)} (F1: ${fmtPct(bestMetrics.f1)})`;
    $("#kpiTopFactor").textContent = topImp.short || topImp.label;
    $("#kpiTopFactorWeight").textContent = `Kontribusi relatif ${(topImp.importance * 100).toFixed(1)}%`;
    $("#donutTotalBadge").textContent = `${total} data`;
    $("#navDatasetCount").textContent = total;
    if (bundle.source === "live") {
      $("#datasetPillText").textContent = `Colab Live · ${total} siswa`;
    } else if (bundle.source === "json") {
      $("#datasetPillText").textContent = `Colab JSON · ${total} siswa`;
    } else {
      $("#datasetPillText").textContent = `Mode Lokal · ${total} siswa`;
    }

    // Donut SVG
    const r = 72;
    const c = 2 * Math.PI * r;
    const lulusDash = (lulus / Math.max(1, total)) * c;
    $("#donutChart").innerHTML = `
      <div class="donut-svg-wrap">
        <svg viewBox="0 0 180 180" width="190" height="190" style="transform: rotate(-90deg);">
          <circle cx="90" cy="90" r="${r}" fill="none" stroke="#ffe4e6" stroke-width="22"></circle>
          <circle cx="90" cy="90" r="${r}" fill="none" stroke="#e11d48" stroke-width="22"
            stroke-dasharray="${c}" stroke-dashoffset="0"></circle>
          <circle cx="90" cy="90" r="${r}" fill="none" stroke="#059669" stroke-width="22"
            stroke-dasharray="${lulusDash} ${c}" stroke-dashoffset="0"></circle>
        </svg>
        <div class="donut-center">
          <strong>${passRate.toFixed(1)}%</strong>
          <span>Lulus</span>
        </div>
      </div>
      <div class="legend-list">
        <div class="legend-item">
          <span class="legend-swatch" style="background:#059669;"></span>
          <div><strong>${lulus} Siswa</strong><small>Lulus (${((lulus / Math.max(1, total)) * 100).toFixed(1)}%)</small></div>
        </div>
        <div class="legend-item">
          <span class="legend-swatch" style="background:#e11d48;"></span>
          <div><strong>${tidak} Siswa</strong><small>Tidak Lulus (${((tidak / Math.max(1, total)) * 100).toFixed(1)}%)</small></div>
        </div>
      </div>
    `;

    // Average Comparison Bars (Lulus vs Tidak Lulus)
    const lulusRows = ds.filter((d) => d.status_kelulusan === "Lulus");
    const tidakRows = ds.filter((d) => d.status_kelulusan === "Tidak Lulus");
    const avgOf = (rows, key) =>
      rows.length ? rows.reduce((s, d) => s + Number(d[key] || 0), 0) / rows.length : 0;

    const compKeys = [
      { key: "nilai_rata_rata", label: "Nilai Rata-Rata", max: 100 },
      { key: "nilai_ujian_akhir", label: "Nilai Ujian Akhir", max: 100 },
      { key: "kehadiran_persen", label: "Kehadiran (%)", max: 100 },
      { key: "tugas_selesai_persen", label: "Tugas Selesai (%)", max: 100 },
      { key: "jam_belajar_per_minggu", label: "Jam Belajar/Minggu", max: 30 },
    ];
    $("#avgComparisonChart").innerHTML = compKeys
      .map((item) => {
        const aL = avgOf(lulusRows, item.key);
        const aT = avgOf(tidakRows, item.key);
        return `
          <div style="margin-bottom:12px;">
            <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;">
              <strong style="color:var(--text);">${item.label}</strong>
              <span style="font-variant-numeric:tabular-nums;">
                <span style="color:var(--success);font-weight:700;">${aL.toFixed(1)}</span>
                <span style="color:var(--text-muted);"> vs </span>
                <span style="color:var(--danger);font-weight:700;">${aT.toFixed(1)}</span>
              </span>
            </div>
            <div style="display:flex;flex-direction:column;gap:3px;">
              <div class="hbar-track" style="height:7px;">
                <div class="hbar-fill" style="width:${Math.min(100, (aL / item.max) * 100)}%;background:#059669;"></div>
              </div>
              <div class="hbar-track" style="height:7px;">
                <div class="hbar-fill" style="width:${Math.min(100, (aT / item.max) * 100)}%;background:#e11d48;"></div>
              </div>
            </div>
          </div>
        `;
      })
      .join("");

    // Model summary bars on dashboard
    const colors = { logreg: "#4f46e5", nb: "#0284c7", knn: "#7c3aed", dt: "#0891b2", rf: "#059669" };
    $("#dashboardModelSummary").innerHTML = bundle.keys
      .map((k) => {
        const m = bundle.metrics[k];
        const isBest = k === bundle.bestModelKey;
        const mName = m.name || MODEL_META[k]?.name || k;
        return `
          <div class="hbar-item" style="padding:10px 12px;background:var(--surface-alt);border:1px solid ${isBest ? "var(--primary-border)" : "var(--border)"};border-radius:10px;">
            <div class="hbar-top">
              <span class="name">${esc(mName)} ${isBest ? '<span class="badge badge-primary" style="margin-left:6px;">Terbaik</span>' : ""}</span>
              <span class="val">Akurasi ${fmtPct(m.accuracy)} · F1 ${fmtPct(m.f1)}</span>
            </div>
            <div class="hbar-track">
              <div class="hbar-fill" style="width:${m.accuracy * 100}%;background:${colors[k] || "#4f46e5"};"></div>
            </div>
          </div>
        `;
      })
      .join("");

    drawScatterPlot();
  }

  function drawScatterPlot() {
    const canvas = $("#scatterCanvas");
    if (!canvas) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    const width = Math.max(260, rect.width);
    const height = Math.max(220, rect.height);
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pad = { top: 18, right: 20, bottom: 38, left: 46 };
    const pw = width - pad.left - pad.right;
    const ph = height - pad.top - pad.bottom;

    ctx.clearRect(0, 0, width, height);

    const xs = state.dataset.map((d) => d.nilai_rata_rata);
    const ys = state.dataset.map((d) => d.kehadiran_persen);
    const xMin = Math.floor((Math.min(...xs, 40) - 2) / 5) * 5;
    const xMax = Math.ceil((Math.max(...xs, 100) + 1) / 5) * 5;
    const yMin = Math.floor((Math.min(...ys, 45) - 2) / 5) * 5;
    const yMax = Math.ceil((Math.max(...ys, 100) + 1) / 5) * 5;

    const sx = (v) => pad.left + ((v - xMin) / Math.max(1, xMax - xMin)) * pw;
    const sy = (v) => pad.top + ph - ((v - yMin) / Math.max(1, yMax - yMin)) * ph;

    // Grid lines
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#64748b";
    ctx.font = "11px Segoe UI, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let i = 0; i <= 4; i++) {
      const yv = yMin + ((yMax - yMin) * i) / 4;
      const py = sy(yv);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(width - pad.right, py);
      ctx.stroke();
      ctx.fillText(`${Math.round(yv)}%`, pad.left - 8, py);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 5; i++) {
      const xv = xMin + ((xMax - xMin) * i) / 5;
      const px = sx(xv);
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, height - pad.bottom);
      ctx.stroke();
      ctx.fillText(`${Math.round(xv)}`, px, height - pad.bottom + 8);
    }

    // Axis titles
    ctx.fillStyle = "#475569";
    ctx.font = "600 11px Segoe UI, sans-serif";
    ctx.fillText("Nilai Rata-Rata Rapor", pad.left + pw / 2, height - 15);

    ctx.save();
    ctx.translate(13, pad.top + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Kehadiran (%)", 0, 0);
    ctx.restore();

    // Points
    state.scatterPoints = [];
    for (const d of state.dataset) {
      const px = sx(d.nilai_rata_rata);
      const py = sy(d.kehadiran_persen);
      const isPass = d.status_kelulusan === "Lulus";
      ctx.beginPath();
      ctx.arc(px, py, 4.3, 0, Math.PI * 2);
      ctx.fillStyle = isPass ? "rgba(5, 150, 105, 0.72)" : "rgba(225, 29, 72, 0.72)";
      ctx.fill();
      ctx.strokeStyle = isPass ? "#047857" : "#be123c";
      ctx.lineWidth = 0.8;
      ctx.stroke();
      state.scatterPoints.push({ px, py, data: d });
    }
  }

  /* -------------------- Rendering: Predict View -------------------- */
  function readPredictForm() {
    return {
      nama_siswa: $("#inpNama").value.trim() || "Siswa Baru",
      kelas: $("#inpKelas").value,
      nilai_rata_rata: Number($("#inpNilaiRata").value),
      nilai_ujian_akhir: Number($("#inpNilaiUjian").value),
      kehadiran_persen: Number($("#inpKehadiran").value),
      tugas_selesai_persen: Number($("#inpTugas").value),
      jam_belajar_per_minggu: Number($("#inpJamBelajar").value),
      jumlah_absen_alpha: Number($("#inpAlpha").value),
      ekstrakurikuler: $("#inpEkskul").value,
      dukungan_orang_tua: $("#inpDukungan").value,
    };
  }

  function syncSliderLabels() {
    $("#lblNilaiRata").textContent = Number($("#inpNilaiRata").value).toFixed(1);
    $("#lblNilaiUjian").textContent = Number($("#inpNilaiUjian").value).toFixed(1);
    $("#lblKehadiran").textContent = `${Number($("#inpKehadiran").value)}%`;
    $("#lblTugas").textContent = `${Number($("#inpTugas").value)}%`;
    $("#lblJamBelajar").textContent = `${Number($("#inpJamBelajar").value)} jam`;
    $("#lblAlpha").textContent = `${Number($("#inpAlpha").value)}`;
  }

  function applyPredictionResultToUI(student, res) {
    const isPass = res.label === "Lulus";
    const pct = res.prob * 100;
    const circ = 2 * Math.PI * 50;
    const offset = circ * (1 - res.prob);

    const badgeSuffix = res.sourceLabel && res.sourceLabel !== "Lokal" ? ` · ${res.sourceLabel}` : "";
    $("#resultModelBadge").textContent = `${MODEL_META[res.modelKey]?.short || res.modelKey}${badgeSuffix}`;
    const box = $("#resultStatusBox");
    box.className = `result-status ${isPass ? "lulus" : "tidak"}`;

    const arc = $("#gaugeArc");
    arc.style.strokeDashoffset = offset.toFixed(2);
    arc.style.stroke = isPass ? "#059669" : "#e11d48";
    $("#gaugePct").textContent = `${pct.toFixed(1)}%`;
    $("#gaugePct").style.color = isPass ? "#059669" : "#e11d48";

    const heading = $("#resultHeading");
    heading.textContent = isPass ? "PREDIKSI: LULUS" : "BERISIKO TIDAK LULUS";
    heading.className = `result-heading ${isPass ? "lulus" : "tidak"}`;

    const riskBadgeClass = res.risk === "Rendah" ? "badge-success" : res.risk === "Sedang" ? "badge-warning" : "badge-danger";
    $("#resultMeta").innerHTML = `Siswa: <strong>${esc(student.nama_siswa)}</strong> · Risiko: <span class="badge ${riskBadgeClass}">${res.risk}</span>`;

    // Model votes
    const voteKeys = res.voteKeys || Object.keys(res.probs || {});
    $("#modelVotesList").innerHTML = voteKeys
      .map((k) => {
        const p = res.probs[k];
        const l = p >= 0.5 ? "Lulus" : "Tidak Lulus";
        const isPrimary = k === res.modelKey;
        return `
          <div class="vote-row" style="${isPrimary ? "border-color:var(--primary-border);background:var(--primary-soft);" : ""}">
            <span class="vote-name">${MODEL_META[k]?.name || k}${isPrimary ? " ★" : ""}</span>
            <span class="vote-right">
              <strong>${(p * 100).toFixed(1)}%</strong>
              <span class="badge ${l === "Lulus" ? "badge-success" : "badge-danger"}">${l}</span>
            </span>
          </div>
        `;
      })
      .join("");

    // Per-student top 5 factors
    const top5 = (res.contribs || []).slice(0, 5);
    const maxImpact = Math.max(0.2, ...top5.map((c) => Math.abs(c.impact)));
    $("#contribList").innerHTML = top5
      .map((c) => {
        const pos = c.impact >= 0;
        const w = Math.min(100, (Math.abs(c.impact) / maxImpact) * 100);
        return `
          <div class="contrib-item">
            <div class="contrib-top">
              <span><strong>${esc(c.label)}</strong> (${esc(c.val)})</span>
              <span style="font-weight:700;color:${pos ? "var(--success)" : "var(--danger)"};">
                ${pos ? "+" : ""}${c.impact.toFixed(2)}
              </span>
            </div>
            <div class="contrib-bar-bg">
              <div class="contrib-bar-fill ${pos ? "pos" : "neg"}" style="width:${w}%;"></div>
            </div>
          </div>
        `;
      })
      .join("");

    // Recommendations
    const recs = buildRecommendations(student, res.prob);
    $("#recList").innerHTML = recs.map((r) => `<li>${esc(r)}</li>`).join("");
  }

  function updatePredictionPreview() {
    if (!state.models) return null;
    const student = readPredictForm();
    const pref = $("#inpModelSelect").value;
    const res = predictStudent(student, pref);
    applyPredictionResultToUI(student, res);
    return { student, res };
  }

  /* -------------------- Rendering: Evaluation View -------------------- */
  function renderEvaluation() {
    if (!state.models) return;
    const bundle = getActiveMetricsBundle();
    const banner = $("#evalSourceBanner");
    if (bundle.source === "live") {
      banner.style.display = "flex";
      banner.className = "source-banner live";
      banner.innerHTML = `<span><strong>Sumber Evaluasi: Google Colab Live API</strong> — Menampilkan metrik asli <code>scikit-learn</code> dari server Colab (${bundle.trainCount} latih · ${bundle.testCount} uji).</span><button class="btn btn-secondary btn-sm" id="btnEvalDisconnectColab">Kembali ke Lokal</button>`;
      $("#btnEvalDisconnectColab").addEventListener("click", () => disconnectColabLive());
    } else if (bundle.source === "json") {
      banner.style.display = "flex";
      banner.className = "source-banner json";
      banner.innerHTML = `<span><strong>Sumber Evaluasi: model_colab.json</strong> — Menampilkan metrik asli <code>scikit-learn</code> dari Google Colab (${bundle.trainCount} latih · ${bundle.testCount} uji).</span><button class="btn btn-secondary btn-sm" id="btnEvalResetJson">Reset ke Lokal</button>`;
      $("#btnEvalResetJson").addEventListener("click", () => resetColabToLocal());
    } else {
      banner.style.display = "none";
    }

    if (!bundle.keys.includes(state.selectedEvalModel)) {
      state.selectedEvalModel = bundle.bestModelKey;
    }

    // Model cards
    $("#modelCardsGrid").innerHTML = bundle.keys
      .map((k) => {
        const m = bundle.metrics[k];
        const isBest = k === bundle.bestModelKey;
        const isSel = k === state.selectedEvalModel;
        const titleName = m.name || MODEL_META[k]?.name || k;
        const knnSuffix = bundle.source === "local" && k === "knn" ? ` (k=${state.knnK})` : "";
        return `
          <div class="model-card ${isSel ? "selected" : ""}" data-select-model="${esc(k)}">
            <div class="model-card-head">
              <div>
                <h3>${esc(titleName)}${knnSuffix}</h3>
                <p class="desc">${esc(MODEL_META[k]?.desc || "Model evaluasi dari Google Colab")}</p>
              </div>
              ${isBest ? '<span class="badge badge-primary">Terbaik</span>' : ""}
            </div>
            <div class="metric-mini-grid">
              <div class="metric-mini"><span>Accuracy</span><strong>${fmtPct(m.accuracy)}</strong></div>
              <div class="metric-mini"><span>Precision</span><strong>${fmtPct(m.precision)}</strong></div>
              <div class="metric-mini"><span>Recall</span><strong>${fmtPct(m.recall)}</strong></div>
              <div class="metric-mini"><span>F1-Score</span><strong>${fmtPct(m.f1)}</strong></div>
            </div>
          </div>
        `;
      })
      .join("");

    $$("[data-select-model]").forEach((el) => {
      el.addEventListener("click", () => {
        state.selectedEvalModel = el.dataset.selectModel;
        renderEvaluation();
      });
    });

    // Grouped metrics SVG bar chart
    const metricsList = [
      { key: "accuracy", label: "Accuracy" },
      { key: "precision", label: "Precision" },
      { key: "recall", label: "Recall" },
      { key: "f1", label: "F1-Score" },
    ];
    const palette = { logreg: "#4f46e5", nb: "#0284c7", knn: "#7c3aed", dt: "#0891b2", rf: "#059669" };
    const modelOrder = bundle.keys.map((k) => ({
      key: k,
      color: palette[k] || "#4f46e5",
      name: bundle.metrics[k].name || MODEL_META[k]?.name || k,
    }));
    const W = 540, H = 250, pL = 44, pB = 34, pT = 18, pR = 12;
    const cW = W - pL - pR, cH = H - pT - pB;
    const groupW = cW / metricsList.length;
    const barW = 24;
    const gap = 6;

    let svgBars = "";
    for (let i = 0; i <= 4; i++) {
      const val = i * 25;
      const y = pT + cH - (val / 100) * cH;
      svgBars += `<line x1="${pL}" y1="${y}" x2="${W - pR}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>`;
      svgBars += `<text x="${pL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b">${val}%</text>`;
    }

    metricsList.forEach((met, gi) => {
      const gx = pL + gi * groupW + groupW / 2;
      const totalBW = modelOrder.length * barW + (modelOrder.length - 1) * gap;
      const startX = gx - totalBW / 2;

      modelOrder.forEach((mo, mi) => {
        const v = bundle.metrics[mo.key][met.key];
        const bh = Math.max(2, v * cH);
        const bx = startX + mi * (barW + gap);
        const by = pT + cH - bh;
        svgBars += `<rect x="${bx}" y="${by}" width="${barW}" height="${bh}" rx="4" fill="${mo.color}"><title>${esc(mo.name)} ${met.label}: ${fmtPct(v)}</title></rect>`;
        svgBars += `<text x="${bx + barW / 2}" y="${by - 5}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#334155">${(v * 100).toFixed(0)}</text>`;
      });

      svgBars += `<text x="${gx}" y="${H - 12}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#475569">${met.label}</text>`;
    });

    $("#metricsGroupedChart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${svgBars}</svg>
      <div style="display:flex;gap:16px;justify-content:center;flex-wrap:wrap;margin-top:8px;font-size:12px;">
        ${modelOrder.map((m) => `<span style="display:inline-flex;align-items:center;gap:6px;"><i style="width:10px;height:10px;border-radius:3px;background:${m.color};display:inline-block;"></i>${esc(m.name)}</span>`).join("")}
      </div>
    `;

    // Confusion Matrix
    const selKey = state.selectedEvalModel;
    const cm = bundle.metrics[selKey];
    $("#cmSubtitle").textContent = `Model terpilih: ${cm.name || MODEL_META[selKey]?.name || selKey} (klik kartu model untuk mengganti)`;
    $("#cmTotalBadge").textContent = `${cm.total} data uji`;
    $("#confusionMatrixBox").innerHTML = `
      <div class="cm-grid">
        <div></div>
        <div class="cm-axis-top">Prediksi: Lulus</div>
        <div class="cm-axis-top">Prediksi: Tidak</div>

        <div class="cm-axis-side">Aktual:<br>Lulus</div>
        <div class="cm-cell tp"><strong>${cm.tp}</strong><span>True Positive (TP)</span></div>
        <div class="cm-cell fn"><strong>${cm.fn}</strong><span>False Negative (FN)</span></div>

        <div class="cm-axis-side">Aktual:<br>Tidak</div>
        <div class="cm-cell fp"><strong>${cm.fp}</strong><span>False Positive (FP)</span></div>
        <div class="cm-cell tn"><strong>${cm.tn}</strong><span>True Negative (TN)</span></div>
      </div>
      <p style="font-size:11.5px;color:var(--text-muted);margin:12px 0 0;">
        Benar terprediksi: <strong>${cm.tp + cm.tn}</strong> dari <strong>${cm.total}</strong> siswa uji (${fmtPct(cm.accuracy)}).
      </p>
    `;

    // Feature Importance
    const maxImp = Math.max(0.05, ...bundle.importance.map((x) => x.importance));
    $("#featureImportanceChart").innerHTML = bundle.importance
      .map((item) => {
        const isPos = item.weight >= 0;
        const pct = item.importance * 100;
        const barW = (item.importance / maxImp) * 100;
        return `
          <div class="hbar-item">
            <div class="hbar-top">
              <span class="name">${esc(item.label)} <span class="badge ${isPos ? "badge-success" : "badge-danger"}" style="margin-left:6px;font-size:10px;">${isPos ? "Positif ↑" : "Negatif ↓"}</span></span>
              <span class="val">${pct.toFixed(1)}% (w = ${item.weight >= 0 ? "+" : ""}${item.weight.toFixed(2)})</span>
            </div>
            <div class="hbar-track">
              <div class="hbar-fill" style="width:${barW}%;background:${isPos ? "#4f46e5" : "#e11d48"};"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  /* -------------------- Rendering: Data Explorer & Batch -------------------- */
  function populateClassFilter() {
    const sel = $("#dataClassFilter");
    const cur = sel.value;
    const classes = Array.from(new Set(state.dataset.map((d) => d.kelas))).sort();
    sel.innerHTML = `<option value="all">Semua Kelas</option>` + classes.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
    if (classes.includes(cur)) sel.value = cur;
  }

  function renderDatasetTable() {
    const q = $("#dataSearch").value.trim().toLowerCase();
    const stFilter = $("#dataStatusFilter").value;
    const clFilter = $("#dataClassFilter").value;

    let rows = state.dataset.filter((d) => {
      if (stFilter !== "all" && d.status_kelulusan !== stFilter) return false;
      if (clFilter !== "all" && d.kelas !== clFilter) return false;
      if (q) {
        const hay = `${d.id_siswa} ${d.nama_siswa} ${d.kelas}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    rows.sort((a, b) => {
      const av = a[state.sortKey];
      const bv = b[state.sortKey];
      const dir = state.sortDir === "asc" ? 1 : -1;
      if (typeof av === "number" && typeof bv === "number") return (av - bv) * dir;
      return String(av).localeCompare(String(bv)) * dir;
    });

    const totalPages = Math.max(1, Math.ceil(rows.length / state.pageSize));
    if (state.page > totalPages) state.page = totalPages;
    const start = (state.page - 1) * state.pageSize;
    const slice = rows.slice(start, start + state.pageSize);

    $("#dataResultInfo").textContent = `Menampilkan ${slice.length} dari ${rows.length} data`;
    $("#paginationInfo").textContent = `Halaman ${state.page} dari ${totalPages}`;
    $("#prevPageBtn").disabled = state.page <= 1;
    $("#nextPageBtn").disabled = state.page >= totalPages;

    if (slice.length === 0) {
      $("#datasetTbody").innerHTML = `<tr><td colspan="10" style="text-align:center;color:var(--text-muted);padding:26px;">Tidak ada data yang cocok dengan filter.</td></tr>`;
      return;
    }

    $("#datasetTbody").innerHTML = slice
      .map(
        (d) => `
        <tr>
          <td><strong>${esc(d.id_siswa)}</strong></td>
          <td>${esc(d.nama_siswa)}</td>
          <td>${esc(d.kelas)}</td>
          <td class="num">${Number(d.nilai_rata_rata).toFixed(1)}</td>
          <td class="num">${Number(d.nilai_ujian_akhir).toFixed(1)}</td>
          <td class="num">${Number(d.kehadiran_persen).toFixed(1)}</td>
          <td class="num">${Number(d.tugas_selesai_persen).toFixed(1)}</td>
          <td class="num">${Number(d.jam_belajar_per_minggu).toFixed(1)}</td>
          <td class="num">${d.jumlah_absen_alpha}</td>
          <td><span class="badge ${d.status_kelulusan === "Lulus" ? "badge-success" : "badge-danger"}">${esc(d.status_kelulusan)}</span></td>
        </tr>
      `
      )
      .join("");
  }

  async function runBatchPrediction(rawRows, sourceLabel) {
    const reqCols = [
      "nilai_rata_rata", "nilai_ujian_akhir", "kehadiran_persen",
      "jam_belajar_per_minggu", "tugas_selesai_persen", "jumlah_absen_alpha",
    ];
    const validRows = rawRows.filter((r) => reqCols.every((c) => r[c] !== undefined && r[c] !== "" && Number.isFinite(Number(r[c]))));
    if (validRows.length === 0) {
      toast("CSV batch tidak memiliki kolom fitur numerik yang valid.", "error");
      return;
    }

    const students = validRows.map((r, idx) => normalizeStudentRow(r, idx));
    let results = null;
    let engineLabel = MODEL_META[getActiveMetricsBundle().bestModelKey]?.name || "Model Lokal";

    if (state.colab.mode === "live" && state.colab.url && state.colab.useLiveForPredict) {
      try {
        const res = await fetchWithTimeout(`${state.colab.url}/predict-batch`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ students, model: "best" }),
        }, 15000);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (Array.isArray(data.results) && data.results.length === students.length) {
          results = students.map((stu, i) => {
            const p = data.results[i];
            return {
              ...stu,
              peluang_lulus_persen: Number((p.probability * 100).toFixed(1)),
              prediksi_kelulusan: p.label,
              risiko: p.risk,
              model: `Colab · ${MODEL_META[p.model_key]?.short || p.model_name || p.model_key}`,
            };
          });
          engineLabel = `Google Colab Live (${data.results[0]?.model_name || "Best Model"})`;
        }
      } catch (err) {
        toast("API Colab tidak merespons, beralih ke model lokal: " + err.message, "error");
      }
    }

    if (!results) {
      results = students.map((stu) => {
        const pred = predictStudent(stu, "best");
        return {
          ...stu,
          peluang_lulus_persen: Number((pred.prob * 100).toFixed(1)),
          prediksi_kelulusan: pred.label,
          risiko: pred.risk,
          model: pred.sourceLabel === "Colab JSON" ? "Colab JSON · LogReg" : MODEL_META[pred.modelKey].short,
        };
      });
    }

    state.batchResults = results;
    const lulusN = results.filter((r) => r.prediksi_kelulusan === "Lulus").length;
    $("#batchResultCard").style.display = "block";
    $("#batchResultSubtitle").textContent = `${results.length} siswa diproses (${sourceLabel}) · ${lulusN} diprediksi Lulus, ${results.length - lulusN} Berisiko · Mesin: ${engineLabel}`;

    $("#batchResultTbody").innerHTML = results
      .map(
        (r) => `
        <tr>
          <td><strong>${esc(r.id_siswa)}</strong></td>
          <td>${esc(r.nama_siswa)}</td>
          <td>${esc(r.kelas)}</td>
          <td class="num">${r.nilai_rata_rata.toFixed(1)}</td>
          <td class="num">${r.nilai_ujian_akhir.toFixed(1)}</td>
          <td class="num">${r.kehadiran_persen.toFixed(1)}</td>
          <td class="num"><strong>${r.peluang_lulus_persen.toFixed(1)}%</strong></td>
          <td><span class="badge ${r.prediksi_kelulusan === "Lulus" ? "badge-success" : "badge-danger"}">${r.prediksi_kelulusan}</span></td>
          <td><span class="badge ${r.risiko === "Rendah" ? "badge-success" : r.risiko === "Sedang" ? "badge-warning" : "badge-danger"}">${r.risiko}</span></td>
        </tr>
      `
      )
      .join("");

    $("#batchResultCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
    toast(`Berhasil memprediksi ${results.length} siswa!`, "success");
  }

  function handleTrainCsvUpload(file) {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = parseCSV(String(reader.result || ""));
        if (parsed.length < 10) {
          toast("Dataset minimal harus memiliki 10 baris data valid.", "error");
          return;
        }
        const normalized = parsed
          .map((r, i) => normalizeStudentRow(r, i))
          .filter((r) => r.status_kelulusan !== null && Number.isFinite(r.nilai_rata_rata) && Number.isFinite(r.nilai_ujian_akhir) && Number.isFinite(r.kehadiran_persen));

        const pos = normalized.filter((r) => r.status_kelulusan === "Lulus").length;
        const neg = normalized.length - pos;
        if (normalized.length < 10 || pos < 2 || neg < 2) {
          toast("Dataset harus memuat minimal 2 data Lulus & 2 Tidak Lulus beserta kolom fitur yang valid.", "error");
          return;
        }

        state.dataset = normalized;
        state.datasetName = file.name.replace(/\.csv$/i, "");
        state.page = 1;
        refreshAll();
        toast(`Dataset '${file.name}' dimuat (${normalized.length} siswa) & model dilatih ulang!`, "success");
      } catch (err) {
        toast("Gagal membaca file CSV: " + err.message, "error");
      }
    };
    reader.readAsText(file);
  }

  /* -------------------- History -------------------- */
  function loadHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      state.history = raw ? JSON.parse(raw) : [];
    } catch {
      state.history = [];
    }
  }

  function saveHistory() {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history));
    } catch {
      // Ignore quota errors
    }
    $("#navHistoryCount").textContent = state.history.length;
  }

  function renderHistory() {
    $("#navHistoryCount").textContent = state.history.length;
    const filter = $("#historyFilter").value;
    const list = state.history.filter((h) => filter === "all" || h.label === filter);

    if (list.length === 0) {
      $("#historyContent").innerHTML = `
        <div class="empty-state">
          <h4>Belum ada riwayat prediksi</h4>
          <p>Simpan hasil dari menu <strong>Prediksi Siswa</strong> untuk membandingkan beberapa siswa di sini.</p>
          <button class="btn btn-primary btn-sm" data-goto="predict">Mulai Prediksi Siswa</button>
        </div>
      `;
      $$("#historyContent [data-goto]").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.goto)));
      return;
    }

    $("#historyContent").innerHTML = `
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Waktu</th>
              <th>Nama Siswa</th>
              <th>Kelas</th>
              <th class="num">Rata-Rata</th>
              <th class="num">Ujian</th>
              <th class="num">Hadir (%)</th>
              <th>Model</th>
              <th class="num">Peluang</th>
              <th>Hasil</th>
              <th>Aksi</th>
            </tr>
          </thead>
          <tbody>
            ${list
              .map(
                (h) => `
              <tr>
                <td style="color:var(--text-muted);font-size:11.5px;">${esc(h.waktu)}</td>
                <td><strong>${esc(h.nama_siswa)}</strong></td>
                <td>${esc(h.kelas)}</td>
                <td class="num">${Number(h.nilai_rata_rata).toFixed(1)}</td>
                <td class="num">${Number(h.nilai_ujian_akhir).toFixed(1)}</td>
                <td class="num">${Number(h.kehadiran_persen).toFixed(1)}</td>
                <td><span class="badge badge-muted">${esc(h.model)}</span></td>
                <td class="num"><strong>${Number(h.probPct).toFixed(1)}%</strong></td>
                <td><span class="badge ${h.label === "Lulus" ? "badge-success" : "badge-danger"}">${esc(h.label)}</span></td>
                <td><button class="btn btn-danger-outline btn-sm" data-del-history="${esc(h.id)}">Hapus</button></td>
              </tr>
            `
              )
              .join("")}
          </tbody>
        </table>
      </div>
    `;

    $$("[data-del-history]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.history = state.history.filter((x) => x.id !== btn.dataset.delHistory);
        saveHistory();
        renderHistory();
        toast("Entri riwayat dihapus.");
      });
    });
  }

  /* -------------------- Google Colab Integration -------------------- */
  function normalizeColabUrl(raw) {
    let s = String(raw || "").trim().replace(/\/+$/, "");
    if (!s) return "";
    if (!/^https?:\/\//i.test(s)) s = "https://" + s;
    return s;
  }

  async function fetchWithTimeout(url, options = {}, timeoutMs = 10000) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      return await fetch(url, { ...options, signal: ctrl.signal });
    } finally {
      clearTimeout(timer);
    }
  }

  function loadColabState() {
    try {
      const raw = localStorage.getItem(COLAB_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      state.colab.url = saved.url || "";
      state.colab.useLiveForPredict = saved.useLiveForPredict !== false;
      state.colab.jsonModel = saved.jsonModel || null;
      if (state.colab.jsonModel) {
        state.colab.mode = "json";
      }
    } catch {
      // Ignore corrupt storage
    }
  }

  function saveColabState() {
    try {
      localStorage.setItem(
        COLAB_KEY,
        JSON.stringify({
          url: state.colab.url,
          useLiveForPredict: state.colab.useLiveForPredict,
          jsonModel: state.colab.jsonModel,
        })
      );
    } catch {
      // Ignore quota errors
    }
  }

  function renderColabStatusUI() {
    const mode = state.colab.mode;
    const pill = $("#colabStatusPill");
    const badge = $("#navColabBadge");
    const card = $("#colabStatusCard");
    const title = $("#colabStatusTitle");
    const desc = $("#colabStatusDesc");
    const resetBtn = $("#btnResetColabToLocal");
    const pingBtn = $("#btnPingColab");
    const disBtn = $("#btnDisconnectColab");
    const liveDetails = $("#colabLiveDetails");
    const jsonDetails = $("#colabJsonDetails");

    $("#colabUrlInput").value = state.colab.url || $("#colabUrlInput").value;
    $("#chkUseColabPredict").checked = state.colab.useLiveForPredict;

    pill.classList.remove("colab-live", "colab-json");
    card.classList.remove("live", "json");

    if (mode === "live" && state.colab.health) {
      const h = state.colab.health;
      pill.classList.add("colab-live");
      card.classList.add("live");
      badge.textContent = "Live";
      title.textContent = "Terhubung ke Google Colab (Live API)";
      desc.textContent = `Server Python scikit-learn aktif di ${state.colab.url} · Prediksi & evaluasi langsung memakai model Colab.`;
      resetBtn.style.display = "none";
      pingBtn.style.display = "inline-flex";
      disBtn.style.display = "inline-flex";
      $("#colabLatencyText").textContent = state.colab.latencyMs != null ? `Latensi: ${state.colab.latencyMs} ms` : "";

      liveDetails.style.display = "grid";
      liveDetails.innerHTML = `
        <div class="colab-detail-item"><span>Notebook</span><strong>${esc(h.notebook || "-")}</strong></div>
        <div class="colab-detail-item"><span>Pemilik</span><strong>${esc(h.owner || "-")}</strong></div>
        <div class="colab-detail-item"><span>Dataset Colab</span><strong>${esc(h.dataset_file || "-")} (${h.total_rows || 0} baris)</strong></div>
        <div class="colab-detail-item"><span>Model Terbaik</span><strong>${esc(h.best_model_name || h.best_model || "-")} (${fmtPct(h.best_accuracy || 0)})</strong></div>
        <div class="colab-detail-item"><span>Waktu Training</span><strong>${esc(h.trained_at || "-")}</strong></div>
        <div class="colab-detail-item"><span>Split Latih / Uji</span><strong>${h.train_count || 0} / ${h.test_count || 0}</strong></div>
      `;
    } else if (mode === "json" && state.colab.jsonModel) {
      const jm = state.colab.jsonModel;
      pill.classList.add("colab-json");
      card.classList.add("json");
      badge.textContent = "JSON";
      title.textContent = "Terhubung via model_colab.json (Offline)";
      desc.textContent = `Bobot Logistic Regression & metrik evaluasi asli scikit-learn dari notebook ${jm.notebook || "Colab"} sedang aktif di browser.`;
      resetBtn.style.display = "inline-flex";
      pingBtn.style.display = "none";
      disBtn.style.display = "none";
      liveDetails.style.display = "none";
      $("#colabLatencyText").textContent = "";
    } else {
      badge.textContent = "Lokal";
      title.textContent = "Mode Lokal (Browser ML)";
      desc.textContent = "Saat ini prediksi dijalankan oleh model JavaScript di browser. Hubungkan ke Colab di bawah ini untuk memakai scikit-learn asli dari Google Colab.";
      resetBtn.style.display = "none";
      pingBtn.style.display = "none";
      disBtn.style.display = "none";
      liveDetails.style.display = "none";
      $("#colabLatencyText").textContent = "";
    }

    if (state.colab.jsonModel) {
      const jm = state.colab.jsonModel;
      const best = jm.metrics?.[jm.best_model];
      jsonDetails.style.display = "grid";
      jsonDetails.innerHTML = `
        <div class="colab-detail-item"><span>Notebook</span><strong>${esc(jm.notebook || "-")}</strong></div>
        <div class="colab-detail-item"><span>Pemilik</span><strong>${esc(jm.owner || "-")}</strong></div>
        <div class="colab-detail-item"><span>Dataset</span><strong>${esc(jm.dataset_file || "-")} (${jm.total_rows || 0} baris)</strong></div>
        <div class="colab-detail-item"><span>Model Terbaik</span><strong>${esc(best?.name || jm.best_model || "-")} ${best ? `(${fmtPct(best.accuracy)})` : ""}</strong></div>
      `;
    } else {
      jsonDetails.style.display = "none";
    }
  }

  async function connectColabLive(rawUrl) {
    const url = normalizeColabUrl(rawUrl);
    if (!url) {
      toast("Masukkan URL server Google Colab terlebih dahulu.", "error");
      return;
    }
    const btn = $("#btnConnectColab");
    btn.disabled = true;
    btn.textContent = "Menghubungkan...";
    try {
      const t0 = performance.now();
      const healthRes = await fetchWithTimeout(`${url}/health`, {}, 10000);
      if (!healthRes.ok) throw new Error(`HTTP ${healthRes.status}`);
      const health = await healthRes.json();
      if (health.status !== "ok") throw new Error("Respons /health tidak valid");
      const latency = Math.round(performance.now() - t0);

      let liveMetrics = null;
      try {
        const metRes = await fetchWithTimeout(`${url}/metrics`, {}, 10000);
        if (metRes.ok) liveMetrics = await metRes.json();
      } catch {
        // Metrics endpoint optional fallback
      }

      state.colab.url = url;
      state.colab.mode = "live";
      state.colab.health = health;
      state.colab.liveMetrics = liveMetrics;
      state.colab.latencyMs = latency;
      saveColabState();
      refreshAll();
      toast(`Terhubung ke Google Colab (${latency} ms)!`, "success");
    } catch (err) {
      toast(`Gagal terhubung ke ${url}: ${err.message || "Cek apakah Sel 7 masih berjalan."}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Hubungkan";
    }
  }

  function disconnectColabLive() {
    state.colab.health = null;
    state.colab.liveMetrics = null;
    state.colab.latencyMs = null;
    state.colab.mode = state.colab.jsonModel ? "json" : "local";
    refreshAll();
    toast("Koneksi Live Colab diputuskan.");
  }

  function resetColabToLocal() {
    state.colab.health = null;
    state.colab.liveMetrics = null;
    state.colab.latencyMs = null;
    state.colab.jsonModel = null;
    state.colab.mode = "local";
    saveColabState();
    refreshAll();
    toast("Kembali ke Model Lokal (Browser).");
  }

  function importColabJson(file) {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result || ""));
        if (!parsed.scaler?.mean || !parsed.scaler?.std || !parsed.logreg?.weights || !parsed.metrics) {
          toast("Format file JSON tidak sesuai dengan output Sel 6 (model_colab.json).", "error");
          return;
        }
        state.colab.jsonModel = parsed;
        if (state.colab.mode !== "live") state.colab.mode = "json";
        saveColabState();
        refreshAll();
        toast(`File '${file.name}' berhasil diimpor!`, "success");
      } catch (err) {
        toast("Gagal membaca model_colab.json: " + err.message, "error");
      }
    };
    reader.readAsText(file);
  }

  function inspectIpynbFile(file) {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const nb = JSON.parse(String(reader.result || ""));
        if (!Array.isArray(nb.cells)) {
          toast("File ini bukan notebook Jupyter/Colab (.ipynb) yang valid.", "error");
          return;
        }
        const name = nb.metadata?.colab?.name || file.name;
        const codeCells = nb.cells.filter((c) => c.cell_type === "code");
        const fullSrc = codeCells.map((c) => (Array.isArray(c.source) ? c.source.join("") : String(c.source || ""))).join("\n");
        let owner = "-";
        for (const c of codeCells) {
          const dn = c.metadata?.colab?.executionInfo?.user?.displayName || c.metadata?.executionInfo?.user?.displayName;
          if (dn) { owner = dn; break; }
        }
        const hasML = /sklearn|LogisticRegression|RandomForest|train_test_split/i.test(fullSrc);
        const hasApi = /flask|trycloudflare|\/predict/i.test(fullSrc);
        const hasExport = /model_colab\.json/i.test(fullSrc);

        const previewHtml = codeCells
          .slice(0, 4)
          .map((c, idx) => {
            const code = (Array.isArray(c.source) ? c.source.join("") : String(c.source || "")).trim() || "(sel kosong)";
            return `
              <div class="nb-cell-card">
                <div class="nb-cell-head"><span>Sel Kode #${idx + 1}</span><span>${code.length} karakter</span></div>
                <pre class="nb-cell-code">${esc(code.slice(0, 420))}${code.length > 420 ? "\n..." : ""}</pre>
              </div>
            `;
          })
          .join("");

        $("#ipynbInspectorResult").innerHTML = `
          <div class="colab-detail-grid" style="margin-top:0;">
            <div class="colab-detail-item"><span>Nama Notebook</span><strong>${esc(name)}</strong></div>
            <div class="colab-detail-item"><span>Pemilik</span><strong>${esc(owner)}</strong></div>
            <div class="colab-detail-item"><span>Total Sel / Kode</span><strong>${nb.cells.length} sel / ${codeCells.length} kode</strong></div>
            <div class="colab-detail-item"><span>Status Integrasi</span><strong>${hasApi || hasExport ? "Siap Terhubung ✓" : hasML ? "Ada ML, belum ada API" : "Belum ada model ML"}</strong></div>
          </div>
          ${previewHtml}
          ${!hasApi && !hasExport ? `<p style="font-size:12px;color:var(--warning);margin:10px 0 0;">Notebook ini belum memiliki jembatan API/ekspor JSON. Gunakan tombol <strong>Unduh .ipynb Colab</strong> atau <strong>Salin Kode API Sel 7</strong> di samping.</p>` : ""}
        `;
        toast(`Notebook '${name}' berhasil diperiksa.`, "success");
      } catch (err) {
        toast("Gagal membaca file notebook: " + err.message, "error");
      }
    };
    reader.readAsText(file);
  }

  /* -------------------- Navigation -------------------- */
  const VIEW_TITLES = {
    dashboard: ["Ringkasan", "Analisis dataset & performa model prediksi kelulusan siswa"],
    predict: ["Prediksi Siswa", "Uji profil siswa baru & lihat faktor penentu keputusan model"],
    evaluation: ["Evaluasi Model", "Perbandingan Logistic Regression, Naive Bayes, dan KNN"],
    data: ["Data & Batch CSV", "Kelola dataset latih, upload CSV, dan prediksi massal"],
    history: ["Riwayat Prediksi", "Daftar prediksi individual yang tersimpan di browser"],
    colab: ["Koneksi Google Colab", "Hubungkan web app ke notebook Colab secara live API atau impor model JSON"],
  };

  function switchView(viewId) {
    $$(".nav-item").forEach((btn) => btn.classList.toggle("active", btn.dataset.view === viewId));
    $$(".view-panel").forEach((sec) => sec.classList.toggle("active", sec.id === `view-${viewId}`));
    const [t, s] = VIEW_TITLES[viewId] || VIEW_TITLES.dashboard;
    $("#pageTitle").textContent = t;
    $("#pageSubtitle").textContent = s;

    // Close mobile sidebar
    $("#sidebar").classList.remove("open");
    $("#sidebarBackdrop").classList.remove("show");

    if (viewId === "dashboard") {
      // Wait one frame for visible layout width before drawing canvas
      requestAnimationFrame(() => drawScatterPlot());
    }
    if (viewId === "predict") updatePredictionPreview();
    if (viewId === "evaluation") renderEvaluation();
    if (viewId === "history") renderHistory();
    if (viewId === "colab") renderColabStatusUI();
  }

  function refreshAll() {
    trainAllModels();
    populateClassFilter();
    renderColabStatusUI();
    renderDashboard();
    updatePredictionPreview();
    renderEvaluation();
    renderDatasetTable();
    renderHistory();
  }

  /* -------------------- Event Binding -------------------- */
  function bindSliderPair(rangeId, inputId) {
    const rng = $(rangeId);
    const inp = $(inputId);
    rng.addEventListener("input", () => {
      inp.value = rng.value;
      syncSliderLabels();
      updatePredictionPreview();
    });
    inp.addEventListener("input", () => {
      const v = Number(inp.value);
      if (Number.isFinite(v)) rng.value = Math.max(Number(rng.min), Math.min(Number(rng.max), v));
      syncSliderLabels();
      updatePredictionPreview();
    });
  }

  function setupDropzone(zoneId, inputId, onFile) {
    const zone = $(zoneId);
    const input = $(inputId);
    ["dragenter", "dragover"].forEach((ev) =>
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.remove("dragover");
      })
    );
    zone.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) onFile(file);
    });
    input.addEventListener("change", () => {
      const file = input.files?.[0];
      if (file) onFile(file);
      input.value = "";
    });
  }

  function init() {
    loadHistory();
    loadColabState();
    state.dataset = (window.DEFAULT_STUDENTS || []).map((r, i) => normalizeStudentRow(r, i));

    // Nav
    $$(".nav-item").forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.view)));
    $$("[data-goto]").forEach((btn) =>
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        switchView(btn.dataset.goto);
      })
    );

    // Mobile drawer
    $("#menuToggle").addEventListener("click", () => {
      $("#sidebar").classList.add("open");
      $("#sidebarBackdrop").classList.add("show");
    });
    $("#sidebarBackdrop").addEventListener("click", () => {
      $("#sidebar").classList.remove("open");
      $("#sidebarBackdrop").classList.remove("show");
    });

    // Banner close
    $("#closeBannerBtn").addEventListener("click", () => {
      $("#colabBanner").style.display = "none";
    });

    // Scatter hover tooltip
    const canvas = $("#scatterCanvas");
    const tip = $("#scatterTooltip");
    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let nearest = null;
      let bestDist = 11;
      for (const pt of state.scatterPoints) {
        const dist = Math.hypot(pt.px - mx, pt.py - my);
        if (dist < bestDist) {
          bestDist = dist;
          nearest = pt;
        }
      }
      if (nearest) {
        const d = nearest.data;
        tip.style.opacity = "1";
        tip.style.left = `${Math.min(rect.width - 210, Math.max(8, mx + 12))}px`;
        tip.style.top = `${Math.max(8, my - 66)}px`;
        tip.innerHTML = `<strong>${esc(d.nama_siswa)}</strong> (${esc(d.kelas)})<br>Nilai: ${d.nilai_rata_rata} · Ujian: ${d.nilai_ujian_akhir}<br>Hadir: ${d.kehadiran_persen}% · Status: <b>${esc(d.status_kelulusan)}</b>`;
      } else {
        tip.style.opacity = "0";
      }
    });
    canvas.addEventListener("mouseleave", () => {
      tip.style.opacity = "0";
    });
    window.addEventListener("resize", () => {
      if ($("#view-dashboard").classList.contains("active")) drawScatterPlot();
    });

    // Predict form bindings
    bindSliderPair("#rngNilaiRata", "#inpNilaiRata");
    bindSliderPair("#rngNilaiUjian", "#inpNilaiUjian");
    bindSliderPair("#rngKehadiran", "#inpKehadiran");
    bindSliderPair("#rngTugas", "#inpTugas");
    bindSliderPair("#rngJamBelajar", "#inpJamBelajar");
    bindSliderPair("#rngAlpha", "#inpAlpha");

    ["#inpNama", "#inpKelas", "#inpEkskul", "#inpDukungan", "#inpModelSelect"].forEach((sel) => {
      $(sel).addEventListener("change", updatePredictionPreview);
      $(sel).addEventListener("input", updatePredictionPreview);
    });

    $$("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[btn.dataset.preset];
        if (!p) return;
        $("#inpNama").value = p.nama;
        $("#inpKelas").value = p.kelas;
        $("#inpNilaiRata").value = $("#rngNilaiRata").value = p.nilai_rata_rata;
        $("#inpNilaiUjian").value = $("#rngNilaiUjian").value = p.nilai_ujian_akhir;
        $("#inpKehadiran").value = $("#rngKehadiran").value = p.kehadiran_persen;
        $("#inpTugas").value = $("#rngTugas").value = p.tugas_selesai_persen;
        $("#inpJamBelajar").value = $("#rngJamBelajar").value = p.jam_belajar_per_minggu;
        $("#inpAlpha").value = $("#rngAlpha").value = p.jumlah_absen_alpha;
        $("#inpEkskul").value = p.ekstrakurikuler;
        $("#inpDukungan").value = p.dukungan_orang_tua;
        syncSliderLabels();
        updatePredictionPreview();
      });
    });

    $("#resetPredictForm").addEventListener("click", () => {
      $("#predictForm").reset();
      $("#rngNilaiRata").value = 78;
      $("#rngNilaiUjian").value = 76;
      $("#rngKehadiran").value = 86;
      $("#rngTugas").value = 84;
      $("#rngJamBelajar").value = 14;
      $("#rngAlpha").value = 2;
      syncSliderLabels();
      updatePredictionPreview();
    });

    $("#predictForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const student = readPredictForm();
      const pref = $("#inpModelSelect").value;
      let res = null;
      let modelBadgeForHistory = "";

      if (state.colab.mode === "live" && state.colab.url && state.colab.useLiveForPredict) {
        const submitBtn = e.submitter || $("#predictForm button[type='submit']");
        if (submitBtn) { submitBtn.disabled = true; submitBtn.textContent = "Memprediksi via Colab..."; }
        try {
          const resp = await fetchWithTimeout(`${state.colab.url}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ student, model: pref === "nb" || pref === "knn" ? "best" : pref }),
          }, 10000);
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          const data = await resp.json();
          res = {
            modelKey: data.model_key || "rf",
            prob: Number(data.probability),
            label: data.label,
            risk: data.risk,
            probs: data.probs || {},
            voteKeys: Object.keys(data.probs || {}),
            sourceLabel: "Colab Live",
            contribs: data.contribs || [],
          };
          modelBadgeForHistory = `Colab · ${MODEL_META[res.modelKey]?.short || res.modelKey}`;
          applyPredictionResultToUI(student, res);
        } catch (err) {
          toast("Gagal memanggil API Colab, memakai model lokal: " + err.message, "error");
        } finally {
          if (submitBtn) { submitBtn.disabled = false; submitBtn.textContent = "Prediksi & Simpan Riwayat"; }
        }
      }

      if (!res) {
        const out = updatePredictionPreview();
        if (!out) return;
        res = out.res;
        modelBadgeForHistory = res.sourceLabel === "Colab JSON" ? "Colab JSON · LogReg" : MODEL_META[res.modelKey].short;
      }

      const now = new Date();
      const waktu = now.toLocaleString("id-ID", {
        day: "2-digit", month: "short", year: "numeric",
        hour: "2-digit", minute: "2-digit",
      });
      state.history.unshift({
        id: `H${Date.now()}`,
        waktu,
        ...student,
        model: modelBadgeForHistory,
        probPct: Number((res.prob * 100).toFixed(1)),
        label: res.label,
        risk: res.risk,
      });
      saveHistory();
      toast(`Prediksi '${student.nama_siswa}' (${res.label}) via ${modelBadgeForHistory} disimpan!`, "success");
    });

    // Evaluation controls
    $("#retrainBtn").addEventListener("click", () => {
      state.trainRatio = Number($("#trainRatioSelect").value);
      state.knnK = Number($("#knnKSelect").value);
      state.seed = Number($("#seedInput").value) || 42;
      refreshAll();
      toast("Ketiga model berhasil dilatih ulang!", "success");
    });

    // Data & Batch controls
    $("#btnPickTrainCsv").addEventListener("click", () => $("#trainCsvInput").click());
    $("#btnPickBatchCsv").addEventListener("click", () => $("#batchCsvInput").click());
    setupDropzone("#trainDropzone", "#trainCsvInput", handleTrainCsvUpload);
    setupDropzone("#batchDropzone", "#batchCsvInput", (file) => {
      const reader = new FileReader();
      reader.onload = () => {
        const parsed = parseCSV(String(reader.result || ""));
        runBatchPrediction(parsed, file.name);
      };
      reader.readAsText(file);
    });

    $("#btnRunSampleBatch").addEventListener("click", () => {
      runBatchPrediction(window.SAMPLE_BATCH_STUDENTS || [], "10 Data Contoh");
    });

    $("#btnCloseBatchResult").addEventListener("click", () => {
      $("#batchResultCard").style.display = "none";
    });

    $("#btnExportBatchCsv").addEventListener("click", () => {
      if (!state.batchResults.length) return;
      const headers = [
        "id_siswa", "nama_siswa", "kelas", "nilai_rata_rata", "nilai_ujian_akhir",
        "kehadiran_persen", "jam_belajar_per_minggu", "tugas_selesai_persen",
        "jumlah_absen_alpha", "ekstrakurikuler", "dukungan_orang_tua",
        "model", "peluang_lulus_persen", "prediksi_kelulusan", "risiko",
      ];
      downloadFile("hasil_prediksi_kelulusan.csv", toCSV(state.batchResults, headers));
      toast("File hasil_prediksi_kelulusan.csv diunduh!", "success");
    });

    const exportDatasetFn = (name) => {
      const headers = [
        "id_siswa", "nama_siswa", "kelas", "jenis_kelamin", "nilai_rata_rata",
        "nilai_ujian_akhir", "kehadiran_persen", "jam_belajar_per_minggu",
        "tugas_selesai_persen", "jumlah_absen_alpha", "ekstrakurikuler",
        "dukungan_orang_tua", "status_kelulusan",
      ];
      downloadFile(name, toCSV(state.dataset, headers));
      toast(`File ${name} diunduh!`, "success");
    };
    $("#btnDownloadDatasetCsv").addEventListener("click", () => exportDatasetFn("template_dataset_kelulusan.csv"));
    $("#btnExportActiveDataset").addEventListener("click", () => exportDatasetFn("dataset_kelulusan_aktif.csv"));

    $("#resetDatasetBtn").addEventListener("click", () => {
      state.dataset = (window.DEFAULT_STUDENTS || []).map((r, i) => normalizeStudentRow(r, i));
      state.datasetName = "Dataset Demo";
      state.page = 1;
      refreshAll();
      toast("Dataset dikembalikan ke Dataset Demo (240 siswa).", "success");
    });

    // Dataset search/filter/sort/pagination
    $("#dataSearch").addEventListener("input", () => { state.page = 1; renderDatasetTable(); });
    $("#dataStatusFilter").addEventListener("change", () => { state.page = 1; renderDatasetTable(); });
    $("#dataClassFilter").addEventListener("change", () => { state.page = 1; renderDatasetTable(); });
    $$("th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sort;
        if (state.sortKey === key) state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        else { state.sortKey = key; state.sortDir = "desc"; }
        renderDatasetTable();
      });
    });
    $("#prevPageBtn").addEventListener("click", () => {
      if (state.page > 1) { state.page--; renderDatasetTable(); }
    });
    $("#nextPageBtn").addEventListener("click", () => {
      state.page++; renderDatasetTable();
    });

    // History controls
    $("#historyFilter").addEventListener("change", renderHistory);
    $("#btnExportHistory").addEventListener("click", () => {
      if (!state.history.length) {
        toast("Belum ada riwayat untuk diekspor.", "error");
        return;
      }
      const headers = [
        "waktu", "nama_siswa", "kelas", "nilai_rata_rata", "nilai_ujian_akhir",
        "kehadiran_persen", "tugas_selesai_persen", "jam_belajar_per_minggu",
        "jumlah_absen_alpha", "ekstrakurikuler", "dukungan_orang_tua",
        "model", "probPct", "label", "risk",
      ];
      downloadFile("riwayat_prediksi_kelulusan.csv", toCSV(state.history, headers));
      toast("Riwayat berhasil diekspor!", "success");
    });
    $("#btnClearHistory").addEventListener("click", () => {
      if (!state.history.length) return;
      state.history = [];
      saveHistory();
      renderHistory();
      toast("Semua riwayat prediksi telah dihapus.");
    });

    // Google Colab controls
    $("#btnConnectColab").addEventListener("click", () => connectColabLive($("#colabUrlInput").value));
    $("#colabUrlInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        connectColabLive($("#colabUrlInput").value);
      }
    });
    $("#btnPingColab").addEventListener("click", () => connectColabLive(state.colab.url));
    $("#btnDisconnectColab").addEventListener("click", disconnectColabLive);
    $("#btnResetColabToLocal").addEventListener("click", resetColabToLocal);
    $("#chkUseColabPredict").addEventListener("change", (e) => {
      state.colab.useLiveForPredict = e.target.checked;
      saveColabState();
    });

    $("#btnPickColabJson").addEventListener("click", () => $("#colabJsonInput").click());
    setupDropzone("#colabJsonDropzone", "#colabJsonInput", importColabJson);

    $("#btnPickIpynb").addEventListener("click", () => $("#ipynbInput").click());
    setupDropzone("#ipynbDropzone", "#ipynbInput", inspectIpynbFile);

    $("#btnCopyApiSnippet").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(COLAB_API_SNIPPET);
        toast("Kode API Sel 7 berhasil disalin ke clipboard!", "success");
      } catch {
        const ta = document.createElement("textarea");
        ta.value = COLAB_API_SNIPPET;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
        toast("Kode API Sel 7 berhasil disalin!", "success");
      }
    });

    // Initial render
    syncSliderLabels();
    refreshAll();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
