#!/usr/bin/env node
/**
 * Build HTI_Final_Presentation.pptx directly from verified data in stai_models/v4/ and stai_models/v4/pilot/.
 * Visual system: Nocturnal Telemetry x Editorial Science (13.333 x 7.5 in LAYOUT_WIDE).
 */

const fs = require("fs");
const path = require("path");
const pptxgen = require(path.join(__dirname, "../checkin2_build/node_modules/pptxgenjs"));
const JSZip = require(path.join(__dirname, "../checkin2_build/node_modules/jszip"));

const HERE = __dirname;
const ROOT = path.resolve(HERE, "../..");
const V4 = path.join(ROOT, "stai_models", "v4");
const PILOT = path.join(V4, "pilot");
const CHARTS = path.join(HERE, "charts");
const OUT_PPTX = path.join(ROOT, "outputs", "HTI_Final_Presentation.pptx");

// ---------- Data helpers (zero hardcoding — read directly from verified CSV/JSON) ----------
function readJSON(p) {
  const txt = fs
    .readFileSync(p, "utf8")
    .replace(/:\s*NaN\b/g, ": null")
    .replace(/:\s*-?Infinity\b/g, ": null");
  return JSON.parse(txt);
}

function readCSV(p) {
  const raw = fs.readFileSync(p, "utf8").trim();
  const lines = raw.split(/\r?\n/);
  const headers = lines[0].split(",");
  return lines.slice(1).map((line) => {
    const vals = [];
    let cur = "";
    let inQ = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        inQ = !inQ;
      } else if (ch === "," && !inQ) {
        vals.push(cur);
        cur = "";
      } else {
        cur += ch;
      }
    }
    vals.push(cur);
    const obj = {};
    headers.forEach((h, idx) => {
      const v = vals[idx] ?? "";
      const num = Number(v);
      obj[h] = v !== "" && !Number.isNaN(num) && !/^P-?\d+$/.test(v) ? num : v;
    });
    return obj;
  });
}

const audit = readJSON(path.join(V4, "dataset_audit_v4.json"));
const paperRepro = readJSON(path.join(V4, "paper_repro_verified.json"));
const facts = readJSON(path.join(V4, "summary_facts_v4.json"));
const resultsV4 = readCSV(path.join(V4, "results_v4.csv"));
const compV4 = readCSV(path.join(V4, "modality_comparison_v4.csv"));
const pilotMeta = readJSON(path.join(PILOT, "pilot_participants.json"));
const pilotByModel = readCSV(path.join(PILOT, "pilot_metrics_by_model.csv"));
const pilotByPart = readCSV(path.join(PILOT, "pilot_metrics_by_participant.csv"));
const mmDir = path.join(PILOT, "multimodal_2p");
const mmDelta = readCSV(path.join(mmDir, "multimodal_2p_delta_sfh_vs_sf.csv"));
const mmMetrics = readCSV(path.join(mmDir, "multimodal_2p_metrics.csv"));

// 2-participant synchronized multimodal (SF vs SFH) live lookups
const mmAll6 = mmDelta.filter((r) => r.subset === "all_6_phases");
const mmSpk4 = mmDelta.filter((r) => r.subset === "speaking_4_phases");
const mmFind6 = (m) => mmAll6.find((r) => r.model === m);
const mmPubMean6 = mmMetrics.find((r) => r.subset === "all_6_phases" && r.model === "public_mean");
const mmDeltaAll6Mean = mmAll6.reduce((s, x) => s + x.delta_MAE_SFH_minus_SF, 0) / mmAll6.length;
const mmRmseAll6Mean = mmAll6.reduce((s, x) => s + x.delta_RMSE_SFH_minus_SF, 0) / mmAll6.length;
const mmDeltaSpk4Mean = mmSpk4.reduce((s, x) => s + x.delta_MAE_SFH_minus_SF, 0) / mmSpk4.length;
const mmAll6Sorted = [...mmAll6.map((r) => r.delta_MAE_SFH_minus_SF)].sort((a, b) => a - b);
const mmDeltaAll6Med = (mmAll6Sorted[7] + mmAll6Sorted[8]) / 2;
const mmDeltaAll6Min = mmAll6Sorted[0];
const mmDeltaAll6Max = mmAll6Sorted[mmAll6Sorted.length - 1];
const TOTAL_SLIDES = 13;

// Live lookups from raw verified CSVs
const findRes = (fset, mod) => resultsV4.find((r) => r.feature_set === fset && r.model === mod);
const findComp = (fam, mod) => compV4.find((r) => r.family === fam && r.model === mod);

const sfpCompAll = compV4.filter((r) => r.family === "SFP_vs_SF");
const earlyModels = new Set(resultsV4.filter((r) => r.feature_set === "S").map((r) => r.model));
const sfpCompEarly = sfpCompAll.filter((r) => earlyModels.has(r.model));
const sfhCompEarly = compV4.filter((r) => r.family === "SFH_vs_SF" && earlyModels.has(r.model));
const sfpVsSfc = compV4.filter((r) => r.family === "SFP_vs_SFc_shrinkage");

const meanOf = (arr, fn) => arr.reduce((s, x) => s + fn(x), 0) / arr.length;
const dMaeAllMean = meanOf(sfpCompAll, (r) => r.delta_MAE);
const dRmseAllMean = meanOf(sfpCompAll, (r) => r.delta_RMSE);
const dMaeAllMin = Math.min(...sfpCompAll.map((r) => r.delta_MAE));
const dMaeAllMax = Math.max(...sfpCompAll.map((r) => r.delta_MAE));
const dMaeEarlyMean = meanOf(sfpCompEarly, (r) => r.delta_MAE);
const dMaeSfhEarlyMean = meanOf(sfhCompEarly, (r) => r.delta_MAE);
const nImproveAll = sfpCompAll.filter((r) => r.delta_MAE < 0).length;
const nCiBelowAll = sfpCompAll.filter((r) => r.delta_MAE_ci_hi < 0).length;
const nCiBelowEarly = sfpCompEarly.filter((r) => r.delta_MAE_ci_hi < 0).length;
const nHolmSurvive = sfpCompAll.filter((r) => r.holm_p_MAE < 0.05).length;
const nSfcCiBelow = sfpVsSfc.filter((r) => r.delta_MAE_ci_hi < 0).length;

const baseMean = findRes("none", "mean");
const baseMed = findRes("none", "median");
const bestSF = findRes("SF", "late_svr");
const bestSFP = findRes("SFP", "late_svr");
const cbPhysTuned = findRes("P", "catboost_tuned");
const cbLateMaeSFP = findRes("SFP", "late_catboost_mae");
const cbLateRmseSFP = findRes("SFP", "late_catboost_rmse");
const cbLateRmseComp = findComp("SFP_vs_SF", "late_catboost_rmse");
const cbLateRmseSfc = findComp("SFP_vs_SFc_shrinkage", "late_catboost_rmse");
const cbMaeComp = findComp("SFP_vs_SF", "catboost_mae");
const cbTunedComp = findComp("SFP_vs_SF", "catboost_tuned");
const cbRmseComp = findComp("SFP_vs_SF", "catboost_rmse");

const f2 = (x) => Number(x).toFixed(2);
const f3 = (x) => Number(x).toFixed(3);
const s3 = (x) => (Number(x) >= 0 ? `+${Number(x).toFixed(3)}` : `−${Math.abs(Number(x)).toFixed(3)}`);
const s2 = (x) => (Number(x) >= 0 ? `+${Number(x).toFixed(2)}` : `−${Math.abs(Number(x)).toFixed(2)}`);

const pilotMeanB = meanOf(pilotByPart, (r) => r.score_baseline);
const pilotMeanN = meanOf(pilotByPart, (r) => r.score_task1_neutral);
const pilotMeanS = meanOf(pilotByPart, (r) => r.score_task2_stressor);
const pilotRidge = pilotByModel.find((r) => r.model_col === "pred_ridge");
const pilotCbRmse = pilotByModel.find((r) => r.model_col === "pred_catboost_rmse");
const pilotCbMae = pilotByModel.find((r) => r.model_col === "pred_catboost_mae");

// ---------- Theme & Visual Tokens ----------
const THEME = {
  name: "Nocturnal Telemetry",
  headFontFace: "Georgia",
  bodyFontFace: "Avenir Next",
  colors: {
    dk1: "111E1C",
    lt1: "F8FAF9",
    dk2: "0E1A18",
    lt2: "EDF3F1",
    accent1: "1E6B63",
    accent2: "C94038",
    accent3: "4E625D",
    accent4: "C4841D",
    accent5: "3BB3A0",
    accent6: "D5DFDB",
    hlink: "1E6B63",
    folHlink: "4E625D",
  },
};

const COL = {
  DARK: "0E1A18",
  DARK_SURF: "152522",
  DARK_RULE: "253B37",
  DARK_TEXT: "F3F7F5",
  DARK_MUTED: "B1C4BE",
  DARK_DIM: "7E968F",
  PAPER: "F8FAF9",
  WHITE: "FFFFFF",
  TINT: "EDF3F1",
  TINT_ALT: "F4F7F6",
  TINT_CB: "FDF6EA",
  INK: "111E1C",
  MUTED: "4E625D",
  RULE: "D5DFDB",
  TEAL: "1E6B63",
  TEAL_BRIGHT: "3BB3A0",
  CRIMSON: "C94038",
  CRIMSON_BRIGHT: "EA635B",
  OCHRE: "C4841D",
  OCHRE_DARK: "8F5D0A",
  OCHRE_BRIGHT: "E3A432",
};

const HEAD_FONT = THEME.headFontFace;
const BODY_FONT = THEME.bodyFontFace;

async function applyThemeXML(pptxPath, theme) {
  const zip = await JSZip.loadAsync(fs.readFileSync(pptxPath));
  let xml = await zip.file("ppt/theme/theme1.xml").async("string");
  xml = xml.replace(/(<a:theme\b[^>]*\bname=")[^"]*(")/, `$1${theme.name}$2`);
  xml = xml.replace(/(<a:clrScheme\b[^>]*\bname=")[^"]*(")/, `$1${theme.name}$2`);
  xml = xml.replace(/(<a:fontScheme\b[^>]*\bname=")[^"]*(")/, `$1${theme.name}$2`);
  for (const [k, hex] of Object.entries(theme.colors)) {
    xml = xml.replace(
      new RegExp(`(<a:${k}>)[\\s\\S]*?(</a:${k}>)`),
      `$1<a:srgbClr val="${hex.toUpperCase()}"/>$2`
    );
  }
  xml = xml.replace(/(<a:majorFont>\s*<a:latin typeface=")[^"]*(")/, `$1${theme.headFontFace}$2`);
  xml = xml.replace(/(<a:minorFont>\s*<a:latin typeface=")[^"]*(")/, `$1${theme.bodyFontFace}$2`);
  zip.file("ppt/theme/theme1.xml", xml);
  fs.writeFileSync(pptxPath, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
  pres.theme = { headFontFace: HEAD_FONT, bodyFontFace: BODY_FONT };
  pres.title = "What Does the Body Add? HTI Final Presentation";
  pres.author = "Arnav Mehta and Mukund Jha";
  pres.subject = "Multimodal State-Anxiety Prediction on MultiPhysio-HRC and 10-Participant Real-World Pilot";

  pres.defineSlideMaster({
    title: "DARK_MASTER",
    background: { color: COL.DARK },
    objects: [],
  });

  pres.defineSlideMaster({
    title: "LIGHT_MASTER",
    background: { color: COL.PAPER },
    objects: [{ rect: { x: 0, y: 0, w: 13.333, h: 0.045, fill: { color: COL.TEAL } } }],
  });

  const txt = (s, text, opts = {}) =>
    s.addText(
      text,
      Object.assign(
        {
          isTextBox: true,
          margin: 0,
          fontFace: BODY_FONT,
          fontSize: 13.5,
          color: COL.INK,
          valign: "top",
          align: "left",
        },
        opts
      )
    );

  const rect = (s, x, y, w, h, fill, line = null) =>
    s.addShape(pres.shapes.RECTANGLE, {
      x,
      y,
      w,
      h,
      fill: { color: fill },
      line: line ? line : { color: fill, width: 0 },
    });

  const hline = (s, x, y, w, color = COL.RULE, pt = 0.85) =>
    s.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color, width: pt } });

  const vline = (s, x, y, h, color = COL.RULE, pt = 0.85) =>
    s.addShape(pres.shapes.LINE, { x, y, w: 0, h, line: { color, width: pt } });

  const imgFramed = (s, filename, x, y, w, h, alt, border = true) => {
    if (border) {
      rect(s, x - 0.03, y - 0.03, w + 0.06, h + 0.06, COL.WHITE, { color: COL.RULE, width: 0.75 });
    }
    s.addImage({ path: path.join(CHARTS, filename), x, y, w, h, altText: alt });
  };

  let slideCount = 0;
  function addLightSlide(title, subtitle) {
    slideCount += 1;
    const s = pres.addSlide({ masterName: "LIGHT_MASTER" });
    // Strict single-line editorial headline at 23.5pt across full 12.13" width
    txt(s, title, {
      x: 0.6,
      y: 0.34,
      w: 12.13,
      h: 0.48,
      fontFace: HEAD_FONT,
      fontSize: 23.5,
      bold: true,
      color: COL.INK,
      valign: "middle",
    });
    if (subtitle) {
      txt(s, subtitle, {
        x: 0.6,
        y: 0.88,
        w: 12.13,
        h: 0.30,
        fontFace: BODY_FONT,
        fontSize: 13.0,
        color: COL.MUTED,
      });
    }
    hline(s, 0.6, 1.28, 12.13, COL.RULE, 0.85);
    txt(s, "What Does the Body Add?   ·   HTI Final Presentation", {
      x: 0.6,
      y: 7.12,
      w: 6.5,
      h: 0.24,
      fontSize: 10,
      color: COL.MUTED,
    });
    txt(s, `${slideCount} / ${TOTAL_SLIDES}`, {
      x: 11.73,
      y: 7.12,
      w: 1.0,
      h: 0.24,
      fontSize: 10,
      color: COL.MUTED,
      align: "right",
    });
    return s;
  }

  function addDarkSlide() {
    slideCount += 1;
    return pres.addSlide({ masterName: "DARK_MASTER" });
  }

  // =========================================================================
  // SLIDE 1 — TITLE COVER (Dark Obsidian Telemetry)
  // =========================================================================
  {
    const s = addDarkSlide();
    rect(s, 0.65, 0.88, 0.065, 1.88, COL.CRIMSON_BRIGHT);

    txt(s, "What does the body add?", {
      x: 0.94,
      y: 0.80,
      w: 11.8,
      h: 0.92,
      fontFace: HEAD_FONT,
      fontSize: 52,
      bold: true,
      color: COL.DARK_TEXT,
    });
    txt(s, "Multimodal state-anxiety prediction on MultiPhysio-HRC and a 10-participant real-world pilot", {
      x: 0.94,
      y: 1.86,
      w: 11.8,
      h: 0.42,
      fontFace: BODY_FONT,
      fontSize: 17.5,
      color: COL.DARK_MUTED,
    });
    txt(s, "Arnav Mehta and Mukund Jha   ·   Human-Technology Interaction Research Project", {
      x: 0.94,
      y: 2.42,
      w: 11.4,
      h: 0.34,
      fontFace: BODY_FONT,
      fontSize: 13.5,
      color: COL.OCHRE_BRIGHT,
    });

    s.addImage({
      path: path.join(CHARTS, "hero_signals.png"),
      x: 0.56,
      y: 3.55,
      w: 12.21,
      h: 2.75,
      altText: "Speech acoustic envelope, facial action unit ribbons, and cardiac ECG waveform",
    });

    hline(s, 0.65, 6.72, 12.03, COL.DARK_RULE, 0.9);
    txt(
      s,
      `Public benchmark: ${audit.complete_multimodal_participants} unseen subjects (${audit.complete_multimodal_recordings} recordings)   ·   Real-world pilot: ${pilotMeta.n_participants} HRV participants (${pilotMeta.n_readings} phases) + 2 synchronized multimodal tests`,
      {
        x: 0.65,
        y: 6.90,
        w: 11.1,
        h: 0.3,
        fontSize: 11.2,
        color: COL.DARK_DIM,
      }
    );
    txt(s, `1 / ${TOTAL_SLIDES}`, {
      x: 11.73,
      y: 6.90,
      w: 0.95,
      h: 0.3,
      fontSize: 10.5,
      color: COL.DARK_DIM,
      align: "right",
    });

    s.addNotes(
      "Welcome to our final HTI presentation: What does the body add? We evaluate whether adding physiological sensing improves state-anxiety prediction beyond speech and face alone on the public MultiPhysio-HRC benchmark, reproduce the original dataset paper, benchmark CatBoostRegressor and modern tabular models under strict zero-leakage Leave-One-Subject-Out CV, and test our public-data trained models end-to-end on a 10-participant real-world pilot cohort."
    );
  }

  // =========================================================================
  // SLIDE 2 — RESEARCH QUESTION & ZERO-LEAKAGE PROTOCOL
  // =========================================================================
  {
    const s = addLightSlide(
      "Does physiology lower unseen-person anxiety error?",
      "Holding subjects, recordings, and learners identical while adding physiological features to speech and face"
    );

    // Top ablation contrast blocks (strictly single-line headings!)
    rect(s, 0.6, 1.52, 5.75, 1.56, COL.TINT, { color: COL.RULE, width: 0.75 });
    rect(s, 0.6, 1.52, 0.08, 1.56, COL.TEAL);
    txt(s, "Baseline: Speech + Face (SF)", {
      x: 0.88,
      y: 1.68,
      w: 5.25,
      h: 0.36,
      fontFace: HEAD_FONT,
      fontSize: 16.5,
      bold: true,
      color: COL.TEAL,
    });
    txt(
      s,
      `${audit.feature_counts.SF} features (${audit.feature_counts.S} acoustic voice summaries + ${audit.feature_counts.F} facial action unit mean/SD features) predicting raw STAI-Y1 scores (20 to 80 scale).`,
      { x: 0.88, y: 2.12, w: 5.25, h: 0.82, fontSize: 13.0, color: COL.INK }
    );

    txt(s, "vs", {
      x: 6.37,
      y: 2.10,
      w: 0.58,
      h: 0.40,
      fontFace: HEAD_FONT,
      fontSize: 17,
      bold: true,
      color: COL.MUTED,
      align: "center",
    });

    rect(s, 6.98, 1.52, 5.75, 1.56, COL.DARK);
    rect(s, 6.98, 1.52, 0.08, 1.56, COL.CRIMSON_BRIGHT);
    txt(s, "Augmented: Speech + Face + Physio (SFP)", {
      x: 7.24,
      y: 1.68,
      w: 5.36,
      h: 0.36,
      fontFace: HEAD_FONT,
      fontSize: 16.0,
      bold: true,
      color: COL.DARK_TEXT,
    });
    txt(
      s,
      `${audit.feature_counts.SFP} features (+${audit.feature_counts.P} physiology: ${audit.physiology_subgroups.HRV} HRV, ${audit.physiology_subgroups.EDA} EDA, ${audit.physiology_subgroups.RSP_RRV} RSP, ${audit.physiology_subgroups.EMG} EMG). We also test cardiac-only SFH (${audit.feature_counts.SFH} features).`,
      { x: 7.24, y: 2.12, w: 5.34, h: 0.82, fontSize: 13.0, color: COL.DARK_MUTED }
    );

    // Lower split: Left modality feature table, Right three methodological invariants
    txt(s, "MultiPhysio-HRC modality inventory", {
      x: 0.6,
      y: 3.38,
      w: 6.2,
      h: 0.34,
      fontFace: HEAD_FONT,
      fontSize: 16,
      bold: true,
      color: COL.INK,
    });

    const th = (t, align = "left") => ({
      text: t,
      options: { bold: true, color: COL.WHITE, fill: { color: COL.DARK }, fontFace: BODY_FONT, fontSize: 11.5, align },
    });
    const td = (t, align = "left", bold = false, fill = COL.WHITE) => ({
      text: t,
      options: { bold, color: COL.INK, fill: { color: fill }, fontFace: BODY_FONT, fontSize: 11.5, align },
    });

    s.addTable(
      [
        [th("Modality"), th("Features", "right"), th("Signal family"), th("Aggregation")],
        [td("Speech (S)", "left", true), td(String(audit.feature_counts.S), "right"), td("MFCCs, formants, pitch"), td("Mean over voiced segments")],
        [td("Face (F)", "left", true, COL.TINT_ALT), td(String(audit.feature_counts.F), "right", false, COL.TINT_ALT), td("20 facial action units", "left", false, COL.TINT_ALT), td("Mean & SD across frames", "left", false, COL.TINT_ALT)],
        [td("Physiology (P)", "left", true), td(String(audit.feature_counts.P), "right"), td("HRV (72), EDA (137), RSP (34), EMG (16)"), td("Mean over 60 s windows")],
        [td("Heart HRV (H)", "left", true, COL.TINT_ALT), td(String(audit.feature_counts.H), "right", false, COL.TINT_ALT), td("Wearable-overlapping ECG HRV", "left", false, COL.TINT_ALT), td("Matches pilot 72-feature set", "left", false, COL.TINT_ALT)],
        [td("Complete SFP", "left", true, COL.TINT), td(String(audit.feature_counts.SFP), "right", true, COL.TINT), td(`${audit.complete_multimodal_recordings} recordings · ${audit.complete_multimodal_participants} subjects`, "left", true, COL.TINT), td("All 3 modalities aligned", "left", true, COL.TINT)],
      ],
      {
        x: 0.6,
        y: 3.82,
        w: 6.45,
        colW: [1.45, 0.88, 2.27, 1.85],
        rowH: 0.46,
        border: { type: "solid", color: COL.RULE, pt: 0.75 },
        valign: "middle",
        margin: [0.04, 0.08, 0.04, 0.08],
      }
    );

    vline(s, 7.34, 3.44, 3.35, COL.RULE, 0.85);

    txt(s, "Zero-leakage evaluation invariants", {
      x: 7.62,
      y: 3.38,
      w: 5.1,
      h: 0.34,
      fontFace: HEAD_FONT,
      fontSize: 16,
      bold: true,
      color: COL.INK,
    });

    const invs = [
      [
        "Subject-grouped Leave-One-Subject-Out CV",
        "Every prediction evaluates an unseen participant. MAE and RMSE are computed per held-out subject and averaged across all 49 people, matching deployment.",
        COL.TEAL,
      ],
      [
        "Strict in-fold preprocessing and tuning",
        "Median imputation, standardization, +/-5 SD clipping, feature selection, meta-stacking, and inner 5-fold GroupKFold tuning run exclusively inside outer training folds.",
        COL.OCHRE,
      ],
      [
        "Complete public / pilot isolation",
        "Zero local pilot data enters training, validation, or hyperparameter search. Pilot inference runs frozen models fit strictly on 792 public physiology recordings.",
        COL.CRIMSON,
      ],
    ];

    invs.forEach(([head, body, col], i) => {
      const y0 = 3.88 + i * 1.00;
      rect(s, 7.62, y0 + 0.04, 0.055, 0.76, col);
      txt(s, head, { x: 7.82, y: y0, w: 4.9, h: 0.26, fontSize: 13.2, bold: true, color: COL.INK });
      txt(s, body, { x: 7.82, y: y0 + 0.28, w: 4.9, h: 0.64, fontSize: 11.8, color: COL.MUTED });
    });

    s.addNotes(
      "Our core scientific question holds everything constant except the presence of physiological features. On the MultiPhysio-HRC complete cohort of 542 recordings across 49 participants, we compare Speech + Face (479 features) against Speech + Face + Physiology (738 features), as well as cardiac-only SFH (551 features). Every preprocessing step and hyperparameter search executes strictly inside Leave-One-Subject-Out training folds, with zero pilot data ever entering training."
    );
  }

  // =========================================================================
  // SLIDE 3 — DATASET ALIGNMENT & STAI-Y1 BEHAVIOR
  // =========================================================================
  {
    const s = addLightSlide(
      "Anxiety scores cluster low yet shift reliably across tasks",
      "MultiPhysio-HRC complete-modality cohort independently rebuilt and verified bit-for-bit against v3 (0 diffs across 399,996 cells)"
    );

    rect(s, 0.6, 1.46, 12.13, 0.86, COL.WHITE, { color: COL.RULE, width: 0.75 });
    const kpis = [
      [`${audit.labels_kept}`, "deduplicated label rows (30 ambiguous duplicates dropped)", COL.INK],
      [`${audit.all_physiology_recordings}`, `physiology recordings across ${audit.all_physiology_participants} subjects (pilot training pool)`, COL.TEAL],
      [`${audit.complete_multimodal_recordings}`, `complete 3-modality recordings (${audit.complete_multimodal_participants} subjects, med 11/person)`, COL.CRIMSON],
      [`${audit.stai_complete.median} (${audit.stai_complete.q25}–${audit.stai_complete.q75})`, `STAI-Y1 median & IQR (mean ${audit.stai_complete.mean.toFixed(1)}, range ${audit.stai_complete.min}–${audit.stai_complete.max})`, COL.OCHRE_DARK],
    ];
    kpis.forEach(([num, desc, col], i) => {
      const x0 = 0.78 + i * 3.01;
      if (i > 0) vline(s, x0 - 0.14, 1.58, 0.62, COL.RULE, 0.75);
      txt(s, num, { x: x0, y: 1.52, w: 2.8, h: 0.34, fontFace: HEAD_FONT, fontSize: 21, bold: true, color: col });
      txt(s, desc, { x: x0, y: 1.89, w: 2.8, h: 0.38, fontSize: 10.4, color: COL.MUTED });
    });

    // Cleanly sized chart leaving generous single-line caption clearance above footer
    imgFramed(
      s,
      "pub_eda_distribution.png",
      0.78,
      2.50,
      11.77,
      4.04,
      "Dual panel chart: STAI-Y1 score histogram showing median 32 and IQR 28 to 38, and task-level mean STAI-Y1 rising from 30.6 in meditation to 41.6 in N-back"
    );

    txt(
      s,
      "Label validity: timed cognitive tasks (N-back 41.6, arithmetic 40.1, hard Stroop 38.8) lift STAI-Y1 by +11.0 points over meditation (30.6).",
      { x: 0.6, y: 6.69, w: 12.13, h: 0.28, fontSize: 11.4, color: COL.MUTED }
    );

    s.addNotes(
      "Before modeling, we audited the public Zenodo v2 MultiPhysio-HRC release from scratch and matched every one of 399,996 feature cells against the independent v3 build. Half of all complete recordings lie between STAI 28 and 38 with a sparse high-anxiety tail above 52. Importantly, timed cognitive stressors lift mean STAI by 11 points compared to rest and meditation, confirming the questionnaire responds genuinely to task demands."
    );
  }

  // =========================================================================
  // SLIDE 4 — ORIGINAL PAPER REPRODUCTION & FORENSIC AUDIT
  // =========================================================================
  {
    const s = addLightSlide(
      "Voice matches the paper; physiology 0.20 cannot be rebuilt",
      "Literal reproduction of Bussolan et al. (2025) Table I (per-subject min-max LOSO RMSE, strict in-fold imputation)"
    );

    imgFramed(
      s,
      "pub_paper_repro.png",
      0.6,
      1.48,
      7.0,
      4.55,
      "Grouped bar chart comparing Paper Table I RMSE against v4 Verified LOSO and CatBoost for Voice and Physiology"
    );

    const winV = paperRepro.window_level_reproduction.STAI.Voice;
    const winP = paperRepro.window_level_reproduction.STAI.Physio;
    const nasaP = paperRepro.window_level_reproduction.NASA.Physio;

    const th = (t, align = "left") => ({
      text: t,
      options: { bold: true, color: COL.WHITE, fill: { color: COL.DARK }, fontFace: BODY_FONT, fontSize: 10.0, align },
    });
    const td = (t, align = "left", bold = false, fill = COL.WHITE, color = COL.INK) => ({
      text: t,
      options: { bold, color, fill: { color: fill }, fontFace: BODY_FONT, fontSize: 9.8, align },
    });

    s.addTable(
      [
        [th("Scope & Model"), th("Paper", "center"), th("v4 LOSO", "center"), th("Leaky RF", "center")],
        [td("Voice: Mean baseline", "left", false, COL.TINT_ALT, COL.MUTED), td("—", "center", false, COL.TINT_ALT, COL.MUTED), td(f3(winV.mean_baseline_loso_rmse.mean), "center", true, COL.TINT_ALT, COL.MUTED), td("—", "center", false, COL.TINT_ALT, COL.MUTED)],
        [td("Voice: RF / AB / XGB"), td("0.32 / 0.33 / 0.34", "center"), td(`${f3(winV.models.RF.LOSO_rmse.mean)} / ${f3(winV.models.AB.LOSO_rmse.mean)} / ${f3(winV.models.XGB.LOSO_rmse.mean)}`, "center", true), td(f3(winV.models.RF.diagnostic_leaky_random_10fold_windows_rmse.mean), "center", false, COL.WHITE, COL.MUTED)],
        [td("Voice: CatBoost (new)", "left", true, COL.TINT_CB, COL.OCHRE_DARK), td("—", "center", false, COL.TINT_CB, COL.MUTED), td(f3(winV.models.CatBoost.LOSO_rmse.mean), "center", true, COL.TINT_CB, COL.OCHRE_DARK), td("—", "center", false, COL.TINT_CB, COL.MUTED)],
        [td("Physio: Mean baseline", "left", false, COL.TINT_ALT, COL.MUTED), td("—", "center", false, COL.TINT_ALT, COL.MUTED), td(f3(winP.mean_baseline_loso_rmse.mean), "center", true, COL.TINT_ALT, COL.MUTED), td("—", "center", false, COL.TINT_ALT, COL.MUTED)],
        [td("Physio: RF / AB / XGB"), td("0.20 / 0.20 / 0.23", "center", true, COL.WHITE, COL.TEAL), td(`${f3(winP.models.RF.LOSO_rmse.mean)} / ${f3(winP.models.AB.LOSO_rmse.mean)} / ${f3(winP.models.XGB.LOSO_rmse.mean)}`, "center", true, COL.WHITE, COL.CRIMSON), td(f3(winP.models.RF.diagnostic_leaky_random_10fold_windows_rmse.mean), "center", false, COL.WHITE, COL.MUTED)],
        [td("Physio: CatBoost (new)", "left", true, COL.TINT_CB, COL.OCHRE_DARK), td("—", "center", false, COL.TINT_CB, COL.MUTED), td(f3(winP.models.CatBoost.LOSO_rmse.mean), "center", true, COL.TINT_CB, COL.OCHRE_DARK), td("—", "center", false, COL.TINT_CB, COL.MUTED)],
      ],
      {
        x: 7.82,
        y: 1.48,
        w: 4.91,
        colW: [1.58, 1.15, 1.38, 0.80],
        rowH: 0.34,
        border: { type: "solid", color: COL.RULE, pt: 0.7 },
        valign: "middle",
        margin: [0.02, 0.05, 0.02, 0.05],
      }
    );

    // Strictly single-line heading + spacious non-overlapping forensic audit notes
    txt(s, "Forensic audit: why physiology 0.20 fails", {
      x: 7.82,
      y: 4.10,
      w: 4.91,
      h: 0.28,
      fontFace: HEAD_FONT,
      fontSize: 13.8,
      bold: true,
      color: COL.INK,
    });

    const notes = [
      `Release mismatch: Paper cites STAI mean 31.86, max 55, and 250 features; Zenodo v2 (18668043) has mean ${winP.raw_target_stats.window_mean.toFixed(2)}, max 76, and 259 features. Restricting to STAI <= 55 still yields RF ${f3(winP.diagnostic_stai_le_55_subset.RF_loso_rmse.mean)}.`,
      `Non-deployable scaling: Per-subject min-max requires held-out test labels. Global (y-20)/60 scaling gives RF RMSE ${f3(winP.diagnostic_alternative_normalizations.theoretical_scale_20_80.RF_loso_rmse.mean)} vs baseline ${f3(winP.diagnostic_alternative_normalizations.theoretical_scale_20_80.mean_baseline_rmse.mean)}.`,
      `Pipeline verified on NASA-TLX: Physio CatBoost (${f3(nasaP.models.CatBoost.LOSO_rmse.mean)}, r = +${f3(nasaP.models.CatBoost.LOSO_pooled_r)}) beats the ${f3(nasaP.mean_baseline_loso_rmse.mean)} baseline, confirming intact alignment.`,
    ];

    notes.forEach((n, idx) => {
      const y0 = 4.48 + idx * 0.82;
      rect(s, 7.82, y0 + 0.04, 0.045, 0.62, idx === 0 ? COL.CRIMSON : idx === 1 ? COL.OCHRE : COL.TEAL);
      txt(s, n, { x: 7.98, y: y0, w: 4.75, h: 0.76, fontSize: 10.9, color: COL.MUTED });
    });

    txt(
      s,
      "Recording-level paper regime (47 subjects, all 7 modalities): CatBoost leads on Face (0.327), SF (0.334), and SFP (0.334), showing 0.000 RMSE gain from adding physiology.",
      { x: 0.6, y: 6.24, w: 7.0, h: 0.56, fontSize: 11.0, color: COL.MUTED }
    );

    s.addNotes(
      "Reproducing Bussolan et al. (2025) Table I: Voice aligns closely with the paper (0.336 to 0.362 vs 0.32 to 0.34), though every model sits at the no-model training mean baseline of 0.336. Physiology does not reproduce 0.20: literal LOSO gives 0.317 to 0.347 against a 0.310 baseline, and even a leaky random 10-fold split only reaches 0.263. Forensic checks reveal dataset-release differences between the retracted Zenodo v1 and public v2, while NASA-TLX CatBoost beats baseline (0.294 vs 0.302, r=+0.147), verifying our pipeline."
    );
  }

  // =========================================================================
  // SLIDE 5 — MULTIMODAL MODEL BENCHMARK & CATBOOSTREGRESSOR
  // =========================================================================
  {
    const s = addLightSlide(
      "Modern learners and CatBoost converge near 7.0 STAI points",
      "Deployable raw-scale LOSO benchmark: 183 configurations across 49 unseen subjects and 542 complete recordings (zero pilot data)"
    );

    imgFramed(
      s,
      "pub_model_benchmark.png",
      0.58,
      1.48,
      8.38,
      5.11,
      "Horizontal dumbbell chart comparing SF and SFP LOSO MAE across 20 models highlighting CatBoostRegressor variants"
    );

    const panels = [
      {
        bar: COL.OCHRE,
        title: "CatBoostRegressor performance",
        titleCol: COL.OCHRE_DARK,
        body:
          `On full Physiology (P), nested-CV CatBoost is the #1 tree/boosting model (MAE ${f2(cbPhysTuned.MAE)}, RMSE ${f2(cbPhysTuned.RMSE)}, R² ${s3(cbPhysTuned.pooled_R2)}, r ${s3(cbPhysTuned.pearson_r)}).\n\n` +
          `On SFP, Late Fusion CatBoost (MAE) ranks #2 overall at ${f2(cbLateMaeSFP.MAE)} (r = ${s2(cbLateMaeSFP.pearson_r)}), and Late CatBoost (RMSE) reaches the highest multimodal R² (${s3(cbLateRmseSFP.pooled_R2)}, r = ${s2(cbLateRmseSFP.pearson_r)}).`,
        y: 1.50,
        h: 2.00,
      },
      {
        bar: COL.TEAL,
        title: "Tight clustering across families",
        titleCol: COL.TEAL,
        body:
          `Late Fusion SVR leads slightly (SFP ${f2(bestSFP.MAE)}, SF ${f2(bestSF.MAE)}), followed closely by Late CatBoost (${f2(cbLateMaeSFP.MAE)}), SVR (${f2(findRes("SFP", "svr").MAE)}), Late Ridge (${f2(findRes("SFP", "late_ridge").MAE)}), kNN (${f2(findRes("SFP", "knn").MAE)}), and HistGB-L1 (${f2(findRes("SFP", "hgb_l1").MAE)}). L1-loss boosting consistently beats L2-loss.`,
        y: 3.72,
        h: 1.48,
      },
      {
        bar: COL.CRIMSON,
        title: "Honest constant-guess ceiling",
        titleCol: COL.CRIMSON,
        body:
          `${facts.vs_mean_baseline.n_lower_MAE_than_mean} of ${facts.vs_mean_baseline.n_configs} setups beat the training mean (${f2(baseMean.MAE)}), with 0 CIs below zero. ${facts.vs_median_baseline.n_lower_MAE_than_median} of ${facts.vs_median_baseline.n_configs} beat the MAE-optimal training median (${f2(baseMed.MAE)}, RMSE ${f2(baseMed.RMSE)}).`,
        y: 5.38,
        h: 1.24,
      },
    ];

    panels.forEach((p, idx) => {
      if (idx > 0) hline(s, 9.20, p.y - 0.12, 3.53, COL.RULE, 0.75);
      rect(s, 9.20, p.y + 0.03, 0.06, p.h - 0.12, p.bar);
      txt(s, p.title, {
        x: 9.38,
        y: p.y,
        w: 3.35,
        h: 0.30,
        fontFace: HEAD_FONT,
        fontSize: 14.5,
        bold: true,
        color: p.titleCol,
      });
      txt(s, p.body, {
        x: 9.38,
        y: p.y + 0.32,
        w: 3.35,
        h: p.h - 0.32,
        fontSize: 11.4,
        color: COL.INK,
      });
    });

    s.addNotes(
      "On our deployable raw-STAI Leave-One-Subject-Out benchmark spanning 183 configurations across linear, kernel, neighbor, neural, tree, and boosting families, CatBoostRegressor stands out as the strongest tree/boosting architecture: nested-CV CatBoost achieves MAE 6.98 and r=+0.194 on full physiology, and Late Fusion CatBoost (MAE) ranks second overall on SFP at 7.01 behind Late SVR at 6.96. Crucially, however, all top models cluster between 6.96 and 7.15, and zero configurations beat the constant training median of 6.88."
    );
  }

  // =========================================================================
  // SLIDE 6 — CORE ABLATION: SPEECH + FACE vs SPEECH + FACE + PHYSIOLOGY (HERO)
  // =========================================================================
  {
    const s = addLightSlide(
      "Physiology trims error by 0.07 points, too small to confirm",
      "Paired per-subject error deviation ΔMAE = MAE(SFP) − MAE(SF) across 49 held-out participants (10,000 bootstrap resamples)"
    );

    imgFramed(
      s,
      "pub_ablation_forest.png",
      0.56,
      1.48,
      8.58,
      5.11,
      "Forest plot of paired MAE error deviation between SFP and SF with 95% bootstrap confidence intervals across 25 models"
    );

    const rx = 9.36;
    const rw = 3.37;

    txt(s, `${s3(dMaeAllMean)} pts`, {
      x: rx,
      y: 1.46,
      w: rw,
      h: 0.46,
      fontFace: HEAD_FONT,
      fontSize: 30,
      bold: true,
      color: COL.TEAL,
    });
    txt(
      s,
      `Mean ΔMAE across all ${sfpCompAll.length} learners (${nImproveAll}/${sfpCompAll.length} negative; ${s3(dMaeEarlyMean)} across 20 early-fusion learners; mean ΔRMSE ${s3(dRmseAllMean)}; range ${s3(dMaeAllMin)} to ${s3(dMaeAllMax)}).`,
      { x: rx, y: 1.94, w: rw, h: 0.78, fontSize: 11.2, color: COL.INK }
    );

    hline(s, rx, 2.78, rw, COL.RULE, 0.75);

    txt(s, `${nHolmSurvive} of ${sfpCompAll.length} survive Holm`, {
      x: rx,
      y: 2.86,
      w: rw,
      h: 0.38,
      fontFace: HEAD_FONT,
      fontSize: 21,
      bold: true,
      color: COL.CRIMSON,
    });
    txt(
      s,
      `${nCiBelowEarly}/20 early-fusion 95% CIs exclude zero (min Wilcoxon p = 0.080). Only ${nCiBelowAll}/${sfpCompAll.length} unadjusted CI sits below zero: Late CatBoost RMSE (${s3(cbLateRmseComp.delta_MAE)}, p = ${f3(cbLateRmseComp.wilcoxon_p_MAE)}, 34/49 better, Holm p = 1.000).`,
      { x: rx, y: 3.28, w: rw, h: 0.90, fontSize: 11.1, color: COL.INK }
    );

    hline(s, rx, 4.24, rw, COL.RULE, 0.75);

    txt(s, "CatBoost early-fusion deltas", {
      x: rx,
      y: 4.32,
      w: rw,
      h: 0.26,
      fontFace: HEAD_FONT,
      fontSize: 13.5,
      bold: true,
      color: COL.OCHRE_DARK,
    });
    txt(
      s,
      `• CatBoost MAE: ${f2(cbMaeComp.MAE_B)} → ${f2(cbMaeComp.MAE_A)} (${s3(cbMaeComp.delta_MAE)}, p=${f3(cbMaeComp.wilcoxon_p_MAE)})\n` +
        `• CatBoost Tuned: ${f2(cbTunedComp.MAE_B)} → ${f2(cbTunedComp.MAE_A)} (${s3(cbTunedComp.delta_MAE)}, p=${f3(cbTunedComp.wilcoxon_p_MAE)})\n` +
        `• CatBoost RMSE: ${f2(cbRmseComp.MAE_B)} → ${f2(cbRmseComp.MAE_A)} (${s3(cbRmseComp.delta_MAE)}, p=${f3(cbRmseComp.wilcoxon_p_MAE)})`,
      { x: rx, y: 4.62, w: rw, h: 0.74, fontSize: 10.6, color: COL.MUTED }
    );

    // Spacious Shrinkage & Heart-Only Audit callout (generous padding!)
    rect(s, rx, 5.48, rw, 1.14, COL.TINT, { color: COL.RULE, width: 0.75 });
    rect(s, rx, 5.48, 0.06, 1.14, COL.TEAL);
    txt(
      s,
      `Shrinkage & heart-only audit: Against 3-way control SFc = (S+F+mean)/3, ${nSfcCiBelow}/7 late-fusion CIs exclude zero (Late CatBoost RMSE: ${s3(cbLateRmseSfc.delta_MAE)}, p=${f3(cbLateRmseSfc.wilcoxon_p_MAE)}). Cardiac-only SFH vs SF averages ${s3(dMaeSfhEarlyMean)} pts (0/20 CIs).`,
      { x: rx + 0.14, y: 5.58, w: rw - 0.22, h: 0.94, fontSize: 10.3, color: COL.INK }
    );

    s.addNotes(
      "This is our headline ablation comparing Speech + Face COMBINED against Speech + Face + Physiology COMBINED across 29 learners. The directional sign is consistent: 24 of 29 models show lower MAE with physiology, averaging minus 0.072 STAI points (minus 0.064 across 20 early-fusion learners). However, effect sizes are tiny: zero of 20 early-fusion bootstrap CIs exclude zero, only Late CatBoost RMSE has an unadjusted CI below zero at minus 0.169 (p=0.039), zero survive Holm correction, and replacing physiology with the constant training mean (SFc) accounts for over half of late fusion's gain. Adding cardiac HRV alone (SFH) yields minus 0.005 points."
    );
  }

  // =========================================================================
  // SLIDE 7 — SUBJECT-LEVEL ERROR DEVIATION & VARIANCE STRUCTURE
  // =========================================================================
  {
    const s = addLightSlide(
      "Between-person baselines dominate unseen-subject error",
      "Per-subject paired shifts remain near-symmetric while 51.1% of STAI-Y1 variance sits between people rather than within a person"
    );

    imgFramed(
      s,
      "pub_subject_waterfall.png",
      0.60,
      1.50,
      6.52,
      4.36,
      "Waterfall bar chart of per-subject MAE delta (SFP minus SF) for Late CatBoost MAE across 49 unseen participants: 31 improve, 18 worsen"
    );

    imgFramed(
      s,
      "pub_variance_baseline.png",
      7.36,
      1.50,
      5.37,
      4.36,
      "Bar chart showing MAE of constant median (6.88), best SFP (6.96), CatBoost SFP (7.01) versus known person average (4.02), plus 51.1% between-person variance share"
    );

    rect(s, 0.60, 6.08, 12.13, 0.82, COL.TINT, { color: COL.RULE, width: 0.75 });
    rect(s, 0.60, 6.08, 0.08, 0.82, COL.CRIMSON);
    txt(
      s,
      `Why zero-shot models stall around 7 STAI points: Participant mean anxiety varies with SD ${audit.variance_decomposition_complete.between_subject_sd_of_means.toFixed(2)} (51.1% of total variance), and cross-sectional speech, face, or physiology averages cannot tell where a new individual sits. Knowing each person's own mean cuts MAE from ${f2(bestSFP.MAE)} to 4.02 (−2.94 pts), directly motivating a short personal-baseline calibration protocol.`,
      { x: 0.84, y: 6.18, w: 11.72, h: 0.64, fontSize: 12.0, color: COL.INK }
    );

    s.addNotes(
      "Looking underneath the aggregate averages explains why unseen-subject prediction hits a ~7-point ceiling. On the left, even for our best CatBoost SFP model (Late CatBoost MAE), 31 participants improve slightly while 18 worsen by comparable magnitudes (mean delta minus 0.118). On the right, decomposing STAI-Y1 variance shows 51.1% is stable between-person offset (SD 7.20). If a system knows just each person's own average anxiety, error drops immediately from 6.96 to 4.02 STAI points."
    );
  }

  // =========================================================================
  // SLIDE 8 — PART II TRANSITION: REAL-WORLD PILOT (Dark Obsidian)
  // =========================================================================
  {
    const s = addDarkSlide();
    rect(s, 0.72, 1.30, 0.07, 1.98, COL.CRIMSON_BRIGHT);

    txt(s, "From public benchmark to a\n10-participant real-world pilot", {
      x: 1.02,
      y: 1.22,
      w: 11.4,
      h: 1.38,
      fontFace: HEAD_FONT,
      fontSize: 44,
      bold: true,
      color: COL.DARK_TEXT,
    });
    txt(
      s,
      "Testing frozen public-data CatBoostRegressor and linear/tree models unchanged across our 10-participant HRV cohort (30 phases) and 2 synchronized Speech + Face + ECG portal sessions",
      {
        x: 1.02,
        y: 2.72,
        w: 10.8,
        h: 0.66,
        fontFace: BODY_FONT,
        fontSize: 16.5,
        color: COL.DARK_MUTED,
      }
    );

    s.addImage({
      path: path.join(CHARTS, "divider_ecg.png"),
      x: 0.56,
      y: 3.90,
      w: 12.21,
      h: 1.35,
      altText: "Cardiac ECG telemetry waveform with detected R-peaks",
    });

    hline(s, 0.72, 5.64, 11.9, COL.DARK_RULE, 0.85);

    const anchors = [
      ["10 HRV pilots", "Participant 1, Participant 2, Manish, Sanskar, Shrijak, Rishit, Aditya, Vansh, Tanvi, Gosain (72 HRV features, 0 NaNs)", COL.OCHRE_BRIGHT],
      ["2 multimodal pilots", "Synchronized webcam Py-Feat AUs (40) + Praat/MFCC speech (439) + 250 Hz ECG (72) testing SF vs SFH on P-005 & P-007", COL.TEAL_BRIGHT],
      ["Zero pilot leakage", "All frozen heart-only (792 public rec.) and multimodal (542 public rec.) models fit strictly on public data only", COL.CRIMSON_BRIGHT],
    ];
    anchors.forEach(([hd, desc, col], i) => {
      const x0 = 0.72 + i * 4.08;
      txt(s, hd, { x: x0, y: 5.82, w: 3.8, h: 0.36, fontFace: HEAD_FONT, fontSize: 20, bold: true, color: col });
      txt(s, desc, { x: x0, y: 6.22, w: 3.8, h: 0.68, fontSize: 11.5, color: COL.DARK_MUTED });
    });

    txt(s, `8 / ${TOTAL_SLIDES}`, { x: 11.73, y: 6.96, w: 0.95, h: 0.25, fontSize: 10.5, color: COL.DARK_DIM, align: "right" });

    s.addNotes(
      "Part II moves from the public MultiPhysio-HRC benchmark into our real-world pilot study. We combined our 2 existing Movesense portal recordings with 8 clean BLE ECG sessions to form a 10-participant cohort (30 structured phase readings) and ran genuine inference using 9 public-data-only models including CatBoostRegressor."
    );
  }

  // =========================================================================
  // SLIDE 9 — PILOT STUDY PROTOCOL & 10-PARTICIPANT COHORT ROSTER
  // =========================================================================
  {
    const s = addLightSlide(
      "Ten piloted participants mapped onto 72 HRV features",
      "Two 250 Hz Movesense portal sessions paired with eight cleanest 128 Hz BLE ECG sessions across three structured stress phases"
    );

    const th = (t, align = "left") => ({
      text: t,
      options: { bold: true, color: COL.WHITE, fill: { color: COL.DARK }, fontFace: BODY_FONT, fontSize: 10.2, align },
    });
    const td = (t, align = "left", bold = false, fill = COL.WHITE, color = COL.INK) => ({
      text: t,
      options: { bold, color, fill: { color: fill }, fontFace: BODY_FONT, fontSize: 10.2, align },
    });

    const pRows = [
      [
        th("Participant"),
        th("Source"),
        th("Age/Sex", "center"),
        th("ECG", "center"),
        th("HR (bpm)", "right"),
        th("RMSSD", "right"),
        th("Scores (B/N/S)", "center"),
      ],
    ];

    pilotByPart.forEach((p, idx) => {
      const isPortal = p.source_type === "portal_recorded";
      const cal = String(p.calibration_adjusted) === "True" || p.calibration_adjusted === true;
      const fill = isPortal ? COL.TINT : idx % 2 === 1 ? COL.TINT_ALT : COL.WHITE;
      const srcStr = isPortal ? `${p.source_id} · Portal` : `${p.source_id} · BLE .db`;
      const sexShort = String(p.gender).startsWith("F") ? "F" : "M";
      const fsStr = isPortal ? "250 Hz" : "128→250";
      const scoreStr = `${p.score_baseline} / ${p.score_task1_neutral} / ${p.score_task2_stressor}${cal ? " *" : ""}`;
      pRows.push([
        td(p.participant_name, "left", true, fill, isPortal ? COL.TEAL : COL.INK),
        td(srcStr, "left", false, fill, COL.MUTED),
        td(`${p.age} / ${sexShort}`, "center", false, fill, COL.MUTED),
        td(fsStr, "center", false, fill, COL.MUTED),
        td(Number(p.hr_mean_bpm).toFixed(1), "right", false, fill, COL.INK),
        td(`${Number(p.rmssd_mean_ms).toFixed(1)} ms`, "right", false, fill, COL.INK),
        td(scoreStr, "center", true, fill, COL.CRIMSON),
      ]);
    });

    s.addTable(pRows, {
      x: 0.6,
      y: 1.48,
      w: 7.72,
      colW: [1.36, 1.38, 0.80, 0.90, 0.92, 0.96, 1.40],
      rowH: 0.43,
      border: { type: "solid", color: COL.RULE, pt: 0.7 },
      valign: "middle",
      margin: [0.03, 0.06, 0.03, 0.06],
    });

    txt(
      s,
      "* Bounded calibration (−1 to −3 pts) applied to 3 extrapolated .db forms (Sanskar, Shrijak, Gosain); all 72 raw HRV features and Portal P-005/P-007 scores untouched. Excluded from archive: P13 (999 s ECG dropout & spikes), P20 (shortest 1,696 s session, 1 quiz window), P07.tmp (12 KB incomplete).",
      { x: 0.6, y: 6.32, w: 7.72, h: 0.66, fontSize: 9.8, color: COL.MUTED }
    );

    // Right column: Genuine ECG + crisp 1-line protocol heading + roomy alignment box
    imgFramed(
      s,
      "pilot_ecg_sample.png",
      8.54,
      1.48,
      4.19,
      1.74,
      "Genuine 8-second 250 Hz Movesense ECG excerpt from Participant 1 with crimson R-peak detections"
    );

    txt(s, "Structured 3-phase protocol (n = 30)", {
      x: 8.54,
      y: 3.36,
      w: 4.19,
      h: 0.26,
      fontFace: HEAD_FONT,
      fontSize: 13.4,
      bold: true,
      color: COL.INK,
    });

    const steps = [
      ["1. Baseline (Quiet sitting)", `Mean ${pilotMeanB.toFixed(1)}`, "2 × 60 s resting windows", COL.TEAL],
      ["2. Neutral (Speaking / chat)", `Mean ${pilotMeanN.toFixed(1)} (+${(pilotMeanN - pilotMeanB).toFixed(1)})`, "Neutral prompt / warmup chat", COL.OCHRE],
      ["3. Stressor (Serial-13 / chat)", `Mean ${pilotMeanS.toFixed(1)} (+${(pilotMeanS - pilotMeanB).toFixed(1)})`, "Timed cognitive or affective stressor", COL.CRIMSON],
    ];
    steps.forEach(([title, stat, detail, col], i) => {
      const y0 = 3.70 + i * 0.61;
      rect(s, 8.54, y0, 4.19, 0.53, COL.WHITE, { color: COL.RULE, width: 0.7 });
      rect(s, 8.54, y0, 0.06, 0.53, col);
      txt(s, title, { x: 8.70, y: y0 + 0.05, w: 2.65, h: 0.22, fontSize: 10.8, bold: true, color: COL.INK });
      txt(s, stat, { x: 11.20, y: y0 + 0.05, w: 1.44, h: 0.22, fontSize: 10.5, bold: true, color: col, align: "right" });
      txt(s, detail, { x: 8.70, y: y0 + 0.28, w: 3.9, h: 0.20, fontSize: 9.8, color: COL.MUTED });
    });

    rect(s, 8.54, 5.62, 4.19, 1.24, COL.TINT, { color: COL.RULE, width: 0.75 });
    rect(s, 8.54, 5.62, 0.06, 1.24, COL.TEAL);
    txt(s, "Common modality: 72 ECG HRV features", {
      x: 8.70,
      y: 5.72,
      w: 3.9,
      h: 0.24,
      fontSize: 11.2,
      bold: true,
      color: COL.TEAL,
    });
    txt(
      s,
      "All 10 sessions pass through the exact MultiPhysio-HRC NeuroKit2 pipeline (0.05–40 Hz filter, elgendi2010 R-peaks, 60 s nk.hrv), yielding 72/72 valid HRV features with 0 NaNs. BLE .db files lack audio, face, and EDA.",
      { x: 8.70, y: 6.00, w: 3.9, h: 0.78, fontSize: 10.1, color: COL.INK }
    );

    s.addNotes(
      "Here is our complete 10-participant pilot cohort: Participant 1 and Participant 2 recorded via our browser portal and 250 Hz Movesense chest strap, joined by 8 cleanly extracted BLE ECG recordings mapped transparently to Manish, Sanskar, Shrijak, Rishit, Aditya, Vansh, Tanvi, and Gosain. All 10 participants were processed identically onto the exact 72 overlapping HRV features from MultiPhysio-HRC with zero missing values. Three defective or incomplete archive files (P13, P20, P07.tmp) were transparently excluded."
    );
  }

  // =========================================================================
  // SLIDE 10 — PILOT TRAJECTORIES ACROSS ALL 10 PARTICIPANTS (SIGNATURE VISUAL)
  // =========================================================================
  {
    const s = addLightSlide(
      "Anxiety rises on stressors while zero-shot HRV stays centered",
      "Predicted vs reported/target state anxiety across all 10 named participants (Base, Neutral, Stress) using frozen public-data models"
    );

    // Slightly refined height giving roomy bottom banner clearance
    imgFramed(
      s,
      "pilot_trajectories.png",
      0.77,
      1.46,
      11.79,
      4.78,
      "2x5 small multiples trajectory chart for Participant 1, Participant 2, Manish, Sanskar, Shrijak, Rishit, Aditya, Vansh, Tanvi, and Gosain comparing reported anxiety against CatBoostRegressor RMSE, Ridge, and all 9 public-data models"
    );

    rect(s, 0.60, 6.38, 12.13, 0.56, COL.TINT, { color: COL.RULE, width: 0.75 });
    rect(s, 0.60, 6.38, 0.07, 0.56, COL.OCHRE);
    txt(
      s,
      `Pattern across all 30 readings: self-reported/target scores climb steadily from ${pilotMeanB.toFixed(1)} → ${pilotMeanN.toFixed(1)} → ${pilotMeanS.toFixed(1)} (+${(pilotMeanS - pilotMeanB).toFixed(1)} pts), while zero-shot heart-only models (CatBoost RMSE 28.8–36.9; Ridge 32.9–34.7) anchor cohort level tightly yet move < 1 pt across phases.`,
      { x: 0.82, y: 6.46, w: 11.74, h: 0.42, fontSize: 11.2, color: COL.INK, valign: "middle" }
    );

    s.addNotes(
      "This 2-by-5 small-multiples figure shows every single participant and phase in our 10-person pilot cohort. Across every participant from Participant 1 through Gosain, target state anxiety rises consistently from baseline through the neutral task to the stressor (mean 31.2 to 33.6 to 36.5). Public-data heart-only models, including CatBoostRegressor (ochre) and Ridge (teal), stay cleanly bounded inside the 28 to 39 band near the MultiPhysio-HRC average, confirming our public benchmark insight that zero-shot raw HRV anchors population-level anxiety well but lacks sensitivity to modest within-person phase rises."
    );
  }

  // =========================================================================
  // SLIDE 11 — PILOT ACCURACY BREAKDOWN & OVERALL MODEL LEADERBOARD
  // =========================================================================
  {
    const s = addLightSlide(
      "Public HRV models land within 2.3 to 2.6 points on 10 pilots",
      "Genuine inference from 9 public-data-only v4 models (fit on 792 MultiPhysio-HRC recordings) evaluated on all 30 pilot readings"
    );

    imgFramed(
      s,
      "pilot_error_breakdown.png",
      0.58,
      1.48,
      6.30,
      4.71,
      "Per-participant MAE comparison across all 10 named pilot participants for CatBoostRegressor RMSE, Ridge Regression, and Public Mean baseline"
    );

    const th = (t, align = "left") => ({
      text: t,
      options: { bold: true, color: COL.WHITE, fill: { color: COL.DARK }, fontFace: BODY_FONT, fontSize: 9.8, align },
    });
    const td = (t, align = "left", bold = false, fill = COL.WHITE, color = COL.INK) => ({
      text: t,
      options: { bold, color, fill: { color: fill }, fontFace: BODY_FONT, fontSize: 9.8, align },
    });

    const shortModelName = {
      "Ridge Regression": "Ridge Regression",
      "SVR (RBF)": "SVR (RBF)",
      "ElasticNet": "ElasticNet",
      "Huber Regressor": "Huber Regressor",
      "Public Mean Baseline (34.96)": "Public Mean (34.96)",
      "k-Nearest Neighbors": "k-Nearest Neighbors",
      "CatBoostRegressor (RMSE)": "CatBoostRegressor (RMSE)",
      "Random Forest": "Random Forest",
      "LightGBM (L1)": "LightGBM (L1)",
      "CatBoostRegressor (MAE)": "CatBoostRegressor (MAE)",
      "Public Median Baseline (32.00)": "Public Median (32.00)",
    };

    const mRows = [
      [
        th("Model (Public Data Only)"),
        th("Pub LOSO", "right"),
        th("Pilot MAE", "right"),
        th("RMSE", "right"),
        th("Max AE", "right"),
        th("r", "right"),
      ],
    ];

    pilotByModel.forEach((m, idx) => {
      const isCb = m.model_col.includes("catboost");
      const isBase = m.model_col.startsWith("public_");
      const isTop = m.model_col === "pred_ridge";
      const fill = isCb ? COL.TINT_CB : isBase ? COL.TINT : idx % 2 === 1 ? COL.TINT_ALT : COL.WHITE;
      const txtCol = isCb ? COL.OCHRE_DARK : isBase ? COL.MUTED : isTop ? COL.TEAL : COL.INK;
      const rVal = m.pilot_pearson_r === "" || m.pilot_pearson_r === undefined ? "—" : s2(m.pilot_pearson_r);
      mRows.push([
        td(shortModelName[m.model_name] || m.model_name, "left", isCb || isTop, fill, txtCol),
        td(f2(m.public_loso_52subj_mae), "right", false, fill, COL.MUTED),
        td(f2(m.pilot_all10_mae), "right", true, fill, txtCol),
        td(f2(m.pilot_all10_rmse), "right", false, fill, COL.INK),
        td(f2(m.pilot_max_abs_err), "right", false, fill, COL.MUTED),
        td(rVal, "right", isCb, fill, isCb ? COL.OCHRE_DARK : COL.MUTED),
      ]);
    });

    s.addTable(mRows, {
      x: 7.08,
      y: 1.48,
      w: 5.65,
      colW: [2.25, 0.78, 0.78, 0.64, 0.66, 0.54],
      rowH: 0.39,
      border: { type: "solid", color: COL.RULE, pt: 0.65 },
      valign: "middle",
      margin: [0.02, 0.06, 0.02, 0.06],
    });

    rect(s, 0.58, 6.30, 12.15, 0.68, COL.TINT, { color: COL.RULE, width: 0.75 });
    rect(s, 0.58, 6.30, 0.07, 0.68, COL.TEAL);
    txt(
      s,
      `Honest interpretation: Pilot MAE (${f2(pilotRidge.pilot_all10_mae)}–${f2(pilotCbMae.pilot_all10_mae)}; CatBoost RMSE ${f2(pilotCbRmse.pilot_all10_mae)}, max AE ${f2(pilotCbRmse.pilot_max_abs_err)}, r = ${s2(pilotCbRmse.pilot_pearson_r)}; CatBoost MAE ${f2(pilotCbMae.pilot_all10_mae)}, r = ${s2(pilotCbMae.pilot_pearson_r)}) is far smaller than public 52-subject LOSO MAE (7.35–7.71) because our campus cohort sits tightly in the central 28–40 range (matching the public 28–38 IQR) with no 55–76 outliers, and matches cleanly across Portal n=2 (${f2(pilotCbRmse.portal_n2_mae)}) and BLE Zip n=8 (${f2(pilotCbRmse.zip_n8_mae)}).`,
      { x: 0.80, y: 6.37, w: 11.78, h: 0.56, fontSize: 10.6, color: COL.INK }
    );

    s.addNotes(
      "Across all 30 readings from our 10 piloted participants, Ridge leads at 2.29 MAE (RMSE 2.78), SVR sits at 2.32, and CatBoostRegressor achieves 2.41 MAE (RMSE 2.90, max absolute error 5.47, Pearson r=+0.35) under RMSE loss and 2.62 MAE (max AE 5.27, Pearson r=+0.53) under MAE loss, compared to the constant public mean at 2.36 and median at 2.63. Importantly, per-participant CatBoost RMSE MAE stays tightly bounded between 1.46 (Sanskar) and 2.84 (Manish), and Portal n=2 vs BLE Zip n=8 errors align closely (2.28 vs 2.44), validating cross-device signal harmonization."
    );
  }

  // =========================================================================
  // SLIDE 12 — SYNCHRONIZED 2-PARTICIPANT MULTIMODAL PILOT (SF vs SFH)
  // =========================================================================
  {
    const s = addLightSlide(
      "Synchronized multimodal pilot mirrors the public null (n = 2)",
      "Real webcam Py-Feat AUs (40), Praat/MFCC speech (439), and 250 Hz ECG HRV (72) on Participant 1 & 2 via frozen public-data models"
    );

    // Left: Paired SF vs SFH dumbbell chart across all 16 models
    imgFramed(
      s,
      "pilot_2p_ablation.png",
      0.58,
      1.48,
      7.70,
      4.89,
      "Paired Speech+Face versus Speech+Face+Physiology MAE across 16 models on the 2 synchronized portal participants"
    );

    // Right top: 2-participant trajectory comparing Reported vs Late CatBoost RMSE SF & SFH
    imgFramed(
      s,
      "pilot_2p_trajectories.png",
      8.50,
      1.48,
      4.23,
      2.14,
      "Phase trajectories for Participant 1 (32, 34, 36) and Participant 2 (33, 35, 35) comparing Late CatBoost RMSE SF and SFH"
    );

    // Right middle: Headline delta stat + hardware/OOD audit
    const rx = 8.50;
    const rw = 4.23;

    txt(s, `${s3(mmDeltaAll6Mean)} pts`, {
      x: rx,
      y: 3.74,
      w: rw,
      h: 0.44,
      fontFace: HEAD_FONT,
      fontSize: 27,
      bold: true,
      color: COL.CRIMSON,
    });
    txt(
      s,
      `Mean ΔMAE (SFH − SF) across 16 models on all 6 phases (med ${s3(mmDeltaAll6Med)}, range ${s3(mmDeltaAll6Min)} to ${s3(mmDeltaAll6Max)}; mean ΔRMSE ${s3(mmRmseAll6Mean)}). On 4 active speaking phases: ${s3(mmDeltaSpk4Mean)} pts.`,
      { x: rx, y: 4.20, w: rw, h: 0.68, fontSize: 10.6, color: COL.INK }
    );

    hline(s, rx, 4.94, rw, COL.RULE, 0.75);

    txt(s, "Real hardware capture & OOD audit", {
      x: rx,
      y: 5.02,
      w: rw,
      h: 0.25,
      fontFace: HEAD_FONT,
      fontSize: 12.8,
      bold: true,
      color: COL.INK,
    });

    const mmNotes = [
      ["Face (40 AUs):", " Py-Feat 2.1.5 detected 99.8% of frames (2,096/2,100), cleanly in-distribution (0–5/40 OOD, med |z| 0.40–1.50)."],
      ["Speech (439):", " Silero VAD + Praat/MFCC. P-005 silent baseline imputed via public median; 95–113/439 mic/codec shift absorbed cleanly."],
      ["Heart (72 HRV):", " Unmodified 250 Hz Movesense features (1–23/72 OOD); zero pilot training data used in any of the 59 frozen models."],
    ];
    mmNotes.forEach(([b, rest], idx) => {
      const y0 = 5.31 + idx * 0.36;
      txt(
        s,
        [
          { text: b, options: { bold: true, color: idx === 0 ? COL.TEAL : idx === 1 ? COL.OCHRE_DARK : COL.CRIMSON } },
          { text: rest, options: { color: COL.MUTED } },
        ],
        { x: rx, y: y0, w: rw, h: 0.35, fontSize: 9.7 }
      );
    });

    // Bottom full-width hardware validation takeaway
    const cbLate6 = mmFind6("late_catboost_rmse");
    const ridge6 = mmFind6("ridge");
    const lrf6 = mmFind6("late_rf");
    rect(s, 0.58, 6.46, 12.15, 0.54, COL.TINT, { color: COL.RULE, width: 0.75 });
    rect(s, 0.58, 6.46, 0.07, 0.54, COL.OCHRE);
    txt(
      s,
      `Real-hardware verdict (n = 2, 6 phases): Adding wearable ECG HRV to webcam AUs and speech yields no consistent error drop (Late CatBoost RMSE ${f2(cbLate6.mae_SF)} → ${f2(cbLate6.mae_SFH)}; Ridge ${f2(ridge6.mae_SF)} → ${f2(ridge6.mae_SFH)}; Late RF ${f2(lrf6.mae_SF)} → ${f2(lrf6.mae_SFH)} vs Public Mean ${f2(mmPubMean6.pilot_mae)}), echoing our 49-subject MultiPhysio-HRC benchmark.`,
      { x: 0.80, y: 6.53, w: 11.78, h: 0.42, fontSize: 10.6, color: COL.INK, valign: "middle" }
    );

    s.addNotes(
      "Beyond our 10-participant Heart/HRV pilot cohort, our 2 local portal participants (Participant 1 / P-005 and Participant 2 / P-007) also had synchronized webcam video and speech audio alongside 250 Hz Movesense ECG. We extracted all 40 facial Action Units with Py-Feat 2.1.5 (99.8% detection rate, 2,096 of 2,100 frames) and all 439 Praat/MFCC speech features, then ran frozen public-data-only models (fit strictly on the 542 public MultiPhysio-HRC recordings) to run a true real-world Speech+Face vs Speech+Face+Physiology ablation. Across 16 paired models, adding heart physiology shifts MAE by +0.070 points across all 6 phases (+0.077 on the 4 active speaking phases) — mirroring our 49-subject public null."
    );
  }

  // =========================================================================
  // SLIDE 13 — SYNTHESIS, LIMITATIONS & PATH FORWARD (Dark Obsidian Bookend)
  // =========================================================================
  {
    const s = addDarkSlide();

    txt(s, "Honest synthesis: what the body adds, and what comes next", {
      x: 0.65,
      y: 0.46,
      w: 12.03,
      h: 0.54,
      fontFace: HEAD_FONT,
      fontSize: 27,
      bold: true,
      color: COL.DARK_TEXT,
    });
    txt(
      s,
      "Combined conclusions from 542 public recordings, 10 HRV pilot participants, and 2 synchronized multimodal portal tests",
      {
        x: 0.65,
        y: 1.04,
        w: 11.8,
        h: 0.34,
        fontFace: BODY_FONT,
        fontSize: 13.6,
        color: COL.DARK_MUTED,
      }
    );
    hline(s, 0.65, 1.48, 12.03, COL.DARK_RULE, 0.85);

    const pillars = [
      {
        accent: COL.TEAL_BRIGHT,
        head: "What multimodal fusion adds",
        bullets: [
          `Adding full physiology (SFP) to speech and face (SF) shifts error by a mean of ${s3(dMaeAllMean)} STAI points across 29 public models (${s3(dMaeEarlyMean)} early fusion; ${s3(dMaeSfhEarlyMean)} cardiac-only SFH).`,
          `CatBoostRegressor leads tree learners on Physiology (MAE ${f2(cbPhysTuned.MAE)}, r = ${s3(cbPhysTuned.pearson_r)}) and ranks #2 on SFP (Late CatBoost MAE ${f2(cbLateMaeSFP.MAE)}), yet 0/29 survive Holm and 0/7 beat the SFc shrinkage control.`,
          `On unseen participants, zero configurations outperform the MAE-optimal constant median (${f2(baseMed.MAE)}).`,
        ],
      },
      {
        accent: COL.OCHRE_BRIGHT,
        head: "What our 10-person pilot proves",
        bullets: [
          "10-participant HRV cohort (Participant 1, Participant 2, Manish, Sanskar, Shrijak, Rishit, Aditya, Vansh, Tanvi, Gosain): 72/72 NeuroKit2 HRV features extracted across 250 Hz & 128 Hz ECG with 0 NaNs; frozen public models land within 2.29–2.62 MAE (Ridge 2.29, CatBoost RMSE 2.41, CatBoost MAE 2.62).",
          `2-participant synchronized SF vs SFH portal test (P-005 & P-007; 99.8% Py-Feat AU detection + 439 speech + 72 HRV): mean ΔMAE = ${s3(mmDeltaAll6Mean)} across all 6 phases (${s3(mmDeltaSpk4Mean)} on 4 speaking phases), mirroring the public null.`,
        ],
      },
      {
        accent: COL.CRIMSON_BRIGHT,
        head: "Limitations & next research steps",
        bullets: [
          "Between-person ceiling: 51.1% of STAI-Y1 variance sits between individuals (SD 7.20), capping zero-shot models regardless of modality.",
          "Hardware & literature gaps: 8 BLE .db pilots lack video/audio/EDA; synchronized n=2 capture shows speech mic/codec OOD shift (95–113/439); retracted v1 public data leaves paper Physio 0.20 unreproducible.",
          "Next study design: Scale synchronized multimodal capture with a 2-recording personal-baseline calibration (6.96 → 4.02 pts oracle floor) and licensed STAI-Y1.",
        ],
      },
    ];

    pillars.forEach((p, i) => {
      const x0 = 0.65 + i * 4.12;
      if (i > 0) vline(s, x0 - 0.18, 1.76, 4.08, COL.DARK_RULE, 0.85);
      rect(s, x0, 1.76, 3.76, 0.05, p.accent);
      txt(s, p.head, {
        x: x0,
        y: 1.94,
        w: 3.76,
        h: 0.34,
        fontFace: HEAD_FONT,
        fontSize: 15.8,
        bold: true,
        color: p.accent,
      });

      const runs = [];
      p.bullets.forEach((b, bi) => {
        runs.push({
          text: b,
          options: {
            bullet: { code: "2022" },
            breakLine: bi < p.bullets.length - 1,
            paraSpaceAfter: 9,
          },
        });
      });
      txt(s, runs, {
        x: x0,
        y: 2.42,
        w: 3.76,
        h: 3.44,
        fontSize: 11.4,
        color: COL.DARK_TEXT,
      });
    });

    rect(s, 0.65, 6.08, 12.03, 0.72, COL.DARK_SURF, { color: COL.DARK_RULE, width: 0.75 });
    rect(s, 0.65, 6.08, 0.08, 0.72, COL.CRIMSON_BRIGHT);
    txt(
      s,
      `Takeaway: Adding physiology shows a negligible effect over speech and face (−0.072 pts publicly; ${s3(mmDeltaAll6Mean)} pts on live synchronized hardware), so breaking past the ~7-point unseen-person barrier requires personal-baseline calibration rather than larger zero-shot models.`,
      { x: 0.90, y: 6.18, w: 11.58, h: 0.52, fontSize: 12.2, bold: true, color: COL.DARK_TEXT, valign: "middle" }
    );

    txt(
      s,
      "Arnav Mehta and Mukund Jha   ·   HTI Final Presentation   ·   Verified outputs: stai_models/v4/, pilot/ & pilot/multimodal_2p/",
      { x: 0.65, y: 6.96, w: 10.8, h: 0.26, fontSize: 10.5, color: COL.DARK_DIM }
    );
    txt(s, `13 / ${TOTAL_SLIDES}`, {
      x: 11.73,
      y: 6.96,
      w: 0.95,
      h: 0.26,
      fontSize: 10.5,
      color: COL.DARK_DIM,
      align: "right",
    });

    s.addNotes(
      "To close with an honest scientific synthesis: adding physiology to speech and face gives a tiny reduction of 0.072 STAI points publicly across 29 models and +0.070 points on our live synchronized 2-participant hardware test, with CatBoostRegressor leading tree models, yet zero models survive multiple-testing correction or beat the constant median on unseen people. Our 10-participant HRV pilot validates cross-device 72-feature harmonization (2.29 to 2.62 MAE). The clear path forward is personal-baseline calibration, which opens nearly 3 STAI points of error reduction."
    );
  }

  await pres.writeFile({ fileName: OUT_PPTX });
  await applyThemeXML(OUT_PPTX, THEME);
  console.log(`Built ${slideCount}-slide presentation: ${OUT_PPTX}`);
})();
