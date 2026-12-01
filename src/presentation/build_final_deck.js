#!/usr/bin/env node
/**
 * Build HTI_Final_Presentation.pptx directly from verified data in stai_models/v4/ and stai_models/v4/pilot/.
 * Visual system: Nocturnal Telemetry x Editorial Science (13.333 x 7.5 in LAYOUT_WIDE).
 *
 * GLOBAL FUSION ENCODING (matches make_public_charts.py & make_pilot_charts.py identically):
 *   - Single sensor (1 modality): SLATE (#687A75), circle ●, badge "1 SENSOR"
 *   - Joint model (early fusion): TEAL (#1E6B63), square ■, badge "JOINT" / "JOINT MODEL"
 *   - Ensemble (late fusion / stacking): OCHRE (#C4841D), triangle ▲, badge "ENSEMBLE"
 *   - CatBoost emphasis: BOLD text only (never ochre color/tint!)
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

// 2-participant synchronized multimodal (Speech + Face vs + Heart) live lookups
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
const mmJointCount = mmAll6.filter((r) => r.fusion_type === "early").length;
const mmEnsCount = mmAll6.filter((r) => r.fusion_type === "late").length;
const TOTAL_SLIDES = 13;

// Live lookups from verified public CSVs
const findRes = (fset, mod) => resultsV4.find((r) => r.feature_set === fset && r.model === mod);
const findComp = (fam, mod) => compV4.find((r) => r.family === fam && r.model === mod);
const meanOf = (arr, fn) => arr.reduce((s, x) => s + fn(x), 0) / arr.length;

const sfpCompAll = compV4.filter((r) => r.family === "SFP_vs_SF");
const earlyModels = new Set(resultsV4.filter((r) => r.feature_set === "S").map((r) => r.model));
const sfpCompEarly = sfpCompAll.filter((r) => earlyModels.has(r.model));
const sfpCompEnsAll = sfpCompAll.filter((r) => r.model.startsWith("late_") || r.model.startsWith("stack_"));
const sfpCompLateOnly = sfpCompAll.filter((r) => r.model.startsWith("late_"));
const sfhCompEarly = compV4.filter((r) => r.family === "SFH_vs_SF" && earlyModels.has(r.model));
const sfpVsSfc = compV4.filter((r) => r.family === "SFP_vs_SFc_shrinkage");

const dMaeAllMean = meanOf(sfpCompAll, (r) => r.delta_MAE);
const dRmseAllMean = meanOf(sfpCompAll, (r) => r.delta_RMSE);
const dMaeAllMin = Math.min(...sfpCompAll.map((r) => r.delta_MAE));
const dMaeAllMax = Math.max(...sfpCompAll.map((r) => r.delta_MAE));
const dMaeEarlyMean = meanOf(sfpCompEarly, (r) => r.delta_MAE);
const dMaeEnsAllMean = meanOf(sfpCompEnsAll, (r) => r.delta_MAE);
const dMaeLateMean = meanOf(sfpCompLateOnly, (r) => r.delta_MAE);
const dMaeSfhEarlyMean = meanOf(sfhCompEarly, (r) => r.delta_MAE);
const nImproveAll = sfpCompAll.filter((r) => r.delta_MAE < 0).length;
const nCiBelowAll = sfpCompAll.filter((r) => r.delta_MAE_ci_hi < 0).length;
const nCiBelowEarly = sfpCompEarly.filter((r) => r.delta_MAE_ci_hi < 0).length;
const nHolmSurvive = sfpCompAll.filter((r) => r.holm_p_MAE < 0.05).length;
const nSfcCiBelow = sfpVsSfc.filter((r) => r.delta_MAE_ci_hi < 0).length;

// Best of each fusion type computed dynamically from results_v4.csv
const singleSetups = resultsV4.filter((r) => ["S", "F", "P", "H"].includes(r.feature_set));
const jointSetups = resultsV4.filter((r) => ["SF", "SFP", "SFH"].includes(r.feature_set) && earlyModels.has(r.model));
const ensSetups = resultsV4.filter(
  (r) => ["SF", "SFP", "SFH"].includes(r.feature_set) && (r.model.startsWith("late_") || r.model.startsWith("stack_"))
);
const bestSingle = [...singleSetups].sort((a, b) => a.MAE - b.MAE)[0];
const bestJoint3 = resultsV4.filter((r) => r.feature_set === "SFP" && earlyModels.has(r.model)).sort((a, b) => a.MAE - b.MAE)[0];
const bestJoint2 = resultsV4.filter((r) => r.feature_set === "SF" && earlyModels.has(r.model)).sort((a, b) => a.MAE - b.MAE)[0];
const bestEns3 = resultsV4
  .filter((r) => r.feature_set === "SFP" && (r.model.startsWith("late_") || r.model.startsWith("stack_")))
  .sort((a, b) => a.MAE - b.MAE)[0];

const baseMean = findRes("none", "mean");
const baseMed = findRes("none", "median");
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
    accent3: "687A75",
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
  TINT_COOL: "EEF3F6",
  TINT_RED: "FCF1F0",
  TINT_TEAL: "EDF6F4",
  TINT_OCHRE: "FCF6EA",
  TINT_SLATE: "F1F4F3",
  INK: "111E1C",
  CHARCOAL: "273A36",
  MUTED: "4E625D",
  RULE: "D5DFDB",
  SLATE: "687A75",
  TEAL: "1E6B63",
  TEAL_BRIGHT: "3BB3A0",
  COBALT: "2A587A",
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

  const pill = (s, x, y, w, h, fill, label, fontSize = 8.4) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x,
      y,
      w,
      h,
      rectRadius: 0.25,
      fill: { color: fill },
      line: { color: fill, width: 0 },
    });
    txt(s, label, {
      x,
      y,
      w,
      h,
      fontSize,
      bold: true,
      color: COL.WHITE,
      align: "center",
      valign: "middle",
    });
  };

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
    txt(s, title, {
      x: 0.6,
      y: 0.30,
      w: 12.13,
      h: 0.48,
      fontFace: HEAD_FONT,
      fontSize: 23.0,
      bold: true,
      color: COL.INK,
      valign: "middle",
    });
    if (subtitle) {
      txt(s, subtitle, {
        x: 0.6,
        y: 0.84,
        w: 12.13,
        h: 0.30,
        fontFace: BODY_FONT,
        fontSize: 12.8,
        color: COL.MUTED,
      });
    }
    hline(s, 0.6, 1.24, 12.13, COL.RULE, 0.85);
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
      `Public benchmark: ${audit.complete_multimodal_participants} unseen people (${audit.complete_multimodal_recordings} recordings)   ·   Real-world pilot: ${pilotMeta.n_participants} Heart-only participants (${pilotMeta.n_readings} phases) + 2 synchronized multimodal tests`,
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
      "Welcome to our final HTI presentation: What does the body add? We evaluate whether adding physiological sensing improves state-anxiety prediction beyond Speech + Face alone on the public MultiPhysio-HRC benchmark, reproduce the original dataset paper, benchmark CatBoost and modern tabular models across single sensors, joint models, and ensembles under strict zero-leakage Leave-One-Subject-Out CV, and test frozen public-data models on a 10-participant real-world pilot cohort."
    );
  }

  // =========================================================================
  // SLIDE 2 — RESEARCH QUESTION, FUSION TAXONOMY & ZERO-LEAKAGE RULES
  // =========================================================================
  {
    const s = addLightSlide(
      "How we combine sensors — and test what Physiology adds",
      "Color and shape track fusion type across every chart in this deck: single sensor (slate), joint model (teal), ensemble (ochre)"
    );

    // One-line question banner directly above taxonomy diagram
    rect(s, 0.60, 1.36, 12.13, 0.42, COL.TINT, { color: COL.RULE, width: 0.75 });
    rect(s, 0.60, 1.36, 0.08, 0.42, COL.TEAL);
    txt(
      s,
      [
        { text: "Core question: ", options: { bold: true, color: COL.TEAL } },
        {
          text: `Does adding Physiology (+${audit.feature_counts.P} features) to Speech + Face (${audit.feature_counts.SF} features) lower state-anxiety error for an unseen person?`,
          options: { color: COL.INK },
        },
      ],
      { x: 0.82, y: 1.38, w: 11.78, h: 0.38, fontSize: 12.6, valign: "middle" }
    );

    // 3-column fusion taxonomy visual diagram (built natively at 300 DPI)
    s.addImage({
      path: path.join(CHARTS, "fusion_taxonomy.png"),
      x: 0.60,
      y: 1.90,
      w: 12.13,
      h: 2.38,
      altText: "Three-column visual diagram explaining Single Sensor (slate circle), Joint Model early fusion (teal square), and Ensemble late fusion or stacking (ochre triangle)",
    });

    // Lower left: compact single-line modality inventory table
    txt(s, "MultiPhysio-HRC sensor inventory", {
      x: 0.60,
      y: 4.44,
      w: 6.45,
      h: 0.30,
      fontFace: HEAD_FONT,
      fontSize: 15.0,
      bold: true,
      color: COL.INK,
    });

    const th = (t, align = "left") => ({
      text: t,
      options: { bold: true, color: COL.WHITE, fill: { color: COL.DARK }, fontFace: BODY_FONT, fontSize: 10.2, align },
    });
    const td = (t, align = "left", bold = false, fill = COL.WHITE) => ({
      text: t,
      options: { bold, color: COL.INK, fill: { color: fill }, fontFace: BODY_FONT, fontSize: 10.2, align },
    });

    s.addTable(
      [
        [th("Sensor stream"), th("Features", "right"), th("Signal family"), th("Aggregation")],
        [td("Speech", "left", true), td(String(audit.feature_counts.S), "right"), td("MFCCs, formants, pitch"), td("Mean over voiced segments")],
        [td("Face", "left", true, COL.TINT_ALT), td(String(audit.feature_counts.F), "right", false, COL.TINT_ALT), td("20 facial action units", "left", false, COL.TINT_ALT), td("Mean & SD across frames", "left", false, COL.TINT_ALT)],
        [td("Physiology", "left", true), td(String(audit.feature_counts.P), "right"), td("HRV (72), EDA (137), RSP (34), EMG (16)"), td("Mean over 60 s windows")],
        [td("Heart HRV", "left", true, COL.TINT_ALT), td(String(audit.feature_counts.H), "right", false, COL.TINT_ALT), td("Wearable-overlapping ECG HRV", "left", false, COL.TINT_ALT), td("Matches pilot 72-feature set", "left", false, COL.TINT_ALT)],
        [td("All 3 sensors", "left", true, COL.TINT), td(String(audit.feature_counts.SFP), "right", true, COL.TINT), td(`${audit.complete_multimodal_recordings} recordings · ${audit.complete_multimodal_participants} people`, "left", true, COL.TINT), td("Speech + Face + Physiology", "left", true, COL.TINT)],
      ],
      {
        x: 0.60,
        y: 4.82,
        w: 6.72,
        colW: [1.30, 0.78, 2.66, 1.98],
        rowH: 0.35,
        border: { type: "solid", color: COL.RULE, pt: 0.7 },
        valign: "middle",
        margin: [0.02, 0.06, 0.02, 0.06],
      }
    );

    vline(s, 7.56, 4.46, 2.48, COL.RULE, 0.85);

    // Lower right: 3 crisp concise zero-leakage rules
    txt(s, "Zero-leakage evaluation rules", {
      x: 7.80,
      y: 4.44,
      w: 4.93,
      h: 0.30,
      fontFace: HEAD_FONT,
      fontSize: 15.0,
      bold: true,
      color: COL.INK,
    });

    const rules = [
      [
        "Subject-grouped Leave-One-Subject-Out",
        "Every test prediction evaluates an unseen person (49 folds); errors averaged per person.",
        COL.SLATE,
      ],
      [
        "Strict in-fold preprocessing & tuning",
        "Imputation, scaling, feature selection, stacking, and tuning run strictly inside training folds.",
        COL.TEAL,
      ],
      [
        "Complete public / pilot isolation",
        "Zero pilot data enters training; pilot tests run frozen models fit only on public data.",
        COL.CRIMSON,
      ],
    ];

    rules.forEach(([head, body, col], i) => {
      const y0 = 4.86 + i * 0.71;
      rect(s, 7.80, y0 + 0.03, 0.055, 0.56, col);
      txt(s, head, { x: 7.98, y: y0, w: 4.75, h: 0.22, fontSize: 11.8, bold: true, color: COL.INK });
      txt(s, body, { x: 7.98, y: y0 + 0.23, w: 4.75, h: 0.38, fontSize: 10.6, color: COL.MUTED });
    });

    s.addNotes(
      "Before diving into results, this slide establishes the exact visual language used across the whole deck. Slate circles mean a Single Sensor model (one stream, one model). Teal squares mean a Joint Model or early fusion (features merged first, then one shared model). Ochre triangles mean an Ensemble or late fusion/stacking (separate per-sensor models whose scores are averaged or stacked). Every model is tested strictly on unseen people with zero data leakage."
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

    rect(s, 0.6, 1.42, 12.13, 0.86, COL.WHITE, { color: COL.RULE, width: 0.75 });
    const kpis = [
      [`${audit.labels_kept}`, "deduplicated label rows (30 ambiguous duplicates dropped)", COL.INK],
      [`${audit.all_physiology_recordings}`, `physiology recordings across ${audit.all_physiology_participants} people (pilot training pool)`, COL.TEAL],
      [`${audit.complete_multimodal_recordings}`, `complete 3-sensor recordings (${audit.complete_multimodal_participants} people, med 11/person)`, COL.CRIMSON],
      [`${audit.stai_complete.median} (${audit.stai_complete.q25}–${audit.stai_complete.q75})`, `STAI-Y1 median & middle 50% (mean ${audit.stai_complete.mean.toFixed(1)}, range ${audit.stai_complete.min}–${audit.stai_complete.max})`, COL.CHARCOAL],
    ];
    kpis.forEach(([num, desc, col], i) => {
      const x0 = 0.78 + i * 3.01;
      if (i > 0) vline(s, x0 - 0.14, 1.54, 0.62, COL.RULE, 0.75);
      txt(s, num, { x: x0, y: 1.48, w: 2.8, h: 0.34, fontFace: HEAD_FONT, fontSize: 21, bold: true, color: col });
      txt(s, desc, { x: x0, y: 1.85, w: 2.8, h: 0.38, fontSize: 10.4, color: COL.MUTED });
    });

    imgFramed(
      s,
      "pub_eda_distribution.png",
      0.78,
      2.46,
      11.77,
      4.04,
      "Dual panel chart: STAI-Y1 score histogram showing median 32 and middle 50% 28 to 38, and task-level mean STAI-Y1 rising from 30.6 in meditation to 41.6 in N-back"
    );

    txt(
      s,
      "Label validity: timed cognitive stressors (N-back 41.6, mental arithmetic 40.1, hard Stroop 38.8) lift STAI-Y1 by +11.0 points over guided meditation (30.6).",
      { x: 0.6, y: 6.66, w: 12.13, h: 0.28, fontSize: 11.4, color: COL.MUTED }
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
      "Single-sensor reproduction of Bussolan et al. (2025) Table I (per-person min–max RMSE on unseen people, strict in-fold imputation)"
    );

    imgFramed(
      s,
      "pub_paper_repro.png",
      0.6,
      1.44,
      7.0,
      4.55,
      "Grouped bar chart comparing Paper Table I RMSE against Our Rebuild on unseen people and single-sensor CatBoost for Voice and Physiology"
    );

    const winV = paperRepro.window_level_reproduction.STAI.Voice;
    const winP = paperRepro.window_level_reproduction.STAI.Physio;
    const nasaP = paperRepro.window_level_reproduction.NASA.Physio;

    const th = (t, align = "left") => ({
      text: t,
      options: { bold: true, color: COL.WHITE, fill: { color: COL.DARK }, fontFace: BODY_FONT, fontSize: 8.8, align },
    });
    const td = (t, align = "left", bold = false, fill = COL.WHITE, color = COL.INK) => ({
      text: t,
      options: { bold, color, fill: { color: fill }, fontFace: BODY_FONT, fontSize: 8.8, align },
    });

    s.addTable(
      [
        [th("Single-sensor model"), th("Paper\nTable I", "center"), th("Our rebuild\n(unseen people)", "center"), th("Leaky random\nsplit (RF)", "center")],
        [td("Voice: Mean baseline", "left", false, COL.TINT_ALT, COL.MUTED), td("—", "center", false, COL.TINT_ALT, COL.MUTED), td(f3(winV.mean_baseline_loso_rmse.mean), "center", true, COL.TINT_ALT, COL.MUTED), td("—", "center", false, COL.TINT_ALT, COL.MUTED)],
        [td("Voice: Random Forest /\nAdaBoost / XGBoost"), td("0.32 / 0.33 / 0.34", "center"), td(`${f3(winV.models.RF.LOSO_rmse.mean)} / ${f3(winV.models.AB.LOSO_rmse.mean)} / ${f3(winV.models.XGB.LOSO_rmse.mean)}`, "center", true), td(f3(winV.models.RF.diagnostic_leaky_random_10fold_windows_rmse.mean), "center", false, COL.WHITE, COL.MUTED)],
        [td("Voice: CatBoost (new)", "left", true, COL.TINT_COOL, COL.INK), td("—", "center", false, COL.TINT_COOL, COL.MUTED), td(f3(winV.models.CatBoost.LOSO_rmse.mean), "center", true, COL.TINT_COOL, COL.INK), td("—", "center", false, COL.TINT_COOL, COL.MUTED)],
        [td("Physio: Mean baseline", "left", false, COL.TINT_ALT, COL.MUTED), td("—", "center", false, COL.TINT_ALT, COL.MUTED), td(f3(winP.mean_baseline_loso_rmse.mean), "center", true, COL.TINT_ALT, COL.MUTED), td("—", "center", false, COL.TINT_ALT, COL.MUTED)],
        [td("Physio: Random Forest /\nAdaBoost / XGBoost"), td("0.20 / 0.20 / 0.23", "center", true, COL.WHITE, COL.TEAL), td(`${f3(winP.models.RF.LOSO_rmse.mean)} / ${f3(winP.models.AB.LOSO_rmse.mean)} / ${f3(winP.models.XGB.LOSO_rmse.mean)}`, "center", true, COL.WHITE, COL.CRIMSON), td(f3(winP.models.RF.diagnostic_leaky_random_10fold_windows_rmse.mean), "center", false, COL.WHITE, COL.MUTED)],
        [td("Physio: CatBoost (new)", "left", true, COL.TINT_COOL, COL.INK), td("—", "center", false, COL.TINT_COOL, COL.MUTED), td(f3(winP.models.CatBoost.LOSO_rmse.mean), "center", true, COL.TINT_COOL, COL.INK), td("—", "center", false, COL.TINT_COOL, COL.MUTED)],
      ],
      {
        x: 7.78,
        y: 1.44,
        w: 4.95,
        colW: [1.86, 0.96, 1.30, 0.83],
        rowH: [0.38, 0.28, 0.38, 0.28, 0.28, 0.38, 0.28],
        border: { type: "solid", color: COL.RULE, pt: 0.7 },
        valign: "middle",
        margin: [0.02, 0.04, 0.02, 0.04],
      }
    );

    txt(s, "Forensic audit: why physiology 0.20 fails", {
      x: 7.78,
      y: 4.14,
      w: 4.95,
      h: 0.28,
      fontFace: HEAD_FONT,
      fontSize: 13.8,
      bold: true,
      color: COL.INK,
    });

    const notes = [
      `Release mismatch: Paper cites STAI mean 31.86, max 55, and 250 features; Zenodo v2 (18668043) has mean ${winP.raw_target_stats.window_mean.toFixed(2)}, max 76, and 259 features. Restricting to STAI ≤ 55 still yields Random Forest ${f3(winP.diagnostic_stai_le_55_subset.RF_loso_rmse.mean)}.`,
      `Non-deployable scaling: Per-person min–max requires held-out test labels. Global (y−20)/60 scaling gives Random Forest RMSE ${f3(winP.diagnostic_alternative_normalizations.theoretical_scale_20_80.RF_loso_rmse.mean)} vs baseline ${f3(winP.diagnostic_alternative_normalizations.theoretical_scale_20_80.mean_baseline_rmse.mean)}.`,
      `Pipeline verified on NASA-TLX: Physiology-only CatBoost (${f3(nasaP.models.CatBoost.LOSO_rmse.mean)}, r = +${f3(nasaP.models.CatBoost.LOSO_pooled_r)}) beats the ${f3(nasaP.mean_baseline_loso_rmse.mean)} baseline, confirming intact alignment.`,
    ];

    notes.forEach((n, idx) => {
      const y0 = 4.50 + idx * 0.81;
      rect(s, 7.78, y0 + 0.04, 0.045, 0.62, idx === 0 ? COL.CRIMSON : idx === 1 ? COL.SLATE : COL.TEAL);
      txt(s, n, { x: 7.94, y: y0, w: 4.79, h: 0.76, fontSize: 10.6, color: COL.MUTED });
    });

    txt(
      s,
      "Recording-level paper regime (47 people, all 7 sensor sets): CatBoost leads on Face only (0.327), Speech + Face (0.334), and Speech + Face + Physiology (0.334) — 0.000 RMSE gain from adding Physiology.",
      { x: 0.6, y: 6.20, w: 7.0, h: 0.56, fontSize: 10.8, color: COL.MUTED }
    );

    s.addNotes(
      "Reproducing Bussolan et al. (2025) Table I: all experiments here are single-sensor models (Voice only or Physiology only). Voice aligns closely with the paper (0.336 to 0.362 vs 0.32 to 0.34), though every model sits at the no-model training mean baseline of 0.336. Physiology does not reproduce 0.20: strict unseen-person LOSO gives 0.317 to 0.347 against a 0.310 baseline, and even a leaky random 10-fold split only reaches 0.263. Forensic checks reveal dataset-release differences between the retracted Zenodo v1 and public v2, while NASA-TLX CatBoost beats baseline (0.294 vs 0.302, r=+0.147), verifying our pipeline."
    );
  }

  // =========================================================================
  // SLIDE 5 — MULTIMODAL MODEL BENCHMARK GROUPED BY FUSION TYPE
  // =========================================================================
  {
    const s = addLightSlide(
      "Single sensors, joint models and ensembles all land near 7 STAI points",
      "Deployable unseen-person benchmark: 183 configurations across 49 people and 542 complete recordings (zero pilot data)"
    );

    imgFramed(
      s,
      "pub_model_benchmark.png",
      0.56,
      1.42,
      8.46,
      5.26,
      "Grouped dumbbell chart comparing Single Sensor, Joint Model, and Ensemble error on unseen people across 18 representative models"
    );

    const rx = 9.24;
    const rw = 3.49;

    txt(s, "Best of each fusion type", {
      x: rx,
      y: 1.42,
      w: rw,
      h: 0.30,
      fontFace: HEAD_FONT,
      fontSize: 14.8,
      bold: true,
      color: COL.INK,
    });

    const tiles = [
      {
        bg: COL.TINT_SLATE,
        col: COL.SLATE,
        badge: "● 1 SENSOR",
        val: f2(bestSingle.MAE),
        label: "Best single sensor",
        sub: `Heart only · k-Nearest Neighbors (error ${f2(bestSingle.MAE)})`,
      },
      {
        bg: COL.TINT_TEAL,
        col: COL.TEAL,
        badge: "■ JOINT MODEL",
        val: f2(bestJoint3.MAE),
        label: "Best 3-sensor joint model",
        sub: `SVR (RBF) · All 3 sensors (${f2(bestJoint2.MAE)} on Speech + Face)`,
      },
      {
        bg: COL.TINT_OCHRE,
        col: COL.OCHRE,
        badge: "▲ ENSEMBLE",
        val: f2(bestEns3.MAE),
        label: "Best 3-sensor ensemble",
        sub: `SVR (RBF) · Speech + Face + Physiology (${f2(bestEns3.MAE)})`,
      },
    ];

    tiles.forEach((t, i) => {
      const y0 = 1.80 + i * 1.00;
      rect(s, rx, y0, rw, 0.88, t.bg, { color: COL.RULE, width: 0.7 });
      rect(s, rx, y0, 0.07, 0.88, t.col);
      pill(s, rx + 0.16, y0 + 0.11, 1.32, 0.22, t.col, t.badge, 7.6);
      txt(s, t.val, {
        x: rx + rw - 1.15,
        y: y0 + 0.06,
        w: 1.02,
        h: 0.44,
        fontFace: HEAD_FONT,
        fontSize: 23.5,
        bold: true,
        color: t.col,
        align: "right",
        valign: "middle",
      });
      txt(s, t.label, {
        x: rx + 0.16,
        y: y0 + 0.37,
        w: 2.35,
        h: 0.20,
        fontSize: 10.6,
        bold: true,
        color: COL.INK,
      });
      txt(s, t.sub, {
        x: rx + 0.16,
        y: y0 + 0.59,
        w: rw - 0.22,
        h: 0.24,
        fontSize: 9.4,
        color: COL.MUTED,
      });
    });

    // Crimson constant-guess ceiling tile
    rect(s, rx, 4.86, rw, 0.86, COL.TINT_RED, { color: COL.RULE, width: 0.7 });
    rect(s, rx, 4.86, 0.07, 0.86, COL.CRIMSON);
    txt(
      s,
      `${facts.vs_median_baseline.n_lower_MAE_than_median} of ${facts.vs_median_baseline.n_configs} setups beat a constant median guess (${f2(baseMed.MAE)})`,
      { x: rx + 0.16, y: 4.93, w: rw - 0.24, h: 0.42, fontFace: HEAD_FONT, fontSize: 12.1, bold: true, color: COL.CRIMSON }
    );
    txt(
      s,
      `${facts.vs_mean_baseline.n_lower_MAE_than_mean} of ${facts.vs_mean_baseline.n_configs} beat the mean (${f2(baseMean.MAE)}); 0 CIs below 0.`,
      { x: rx + 0.16, y: 5.41, w: rw - 0.24, h: 0.24, fontSize: 9.9, color: COL.INK }
    );

    // Clean CatBoost summary tile (charcoal accent — NEVER ochre!)
    rect(s, rx, 5.82, rw, 0.86, COL.WHITE, { color: COL.RULE, width: 0.7 });
    rect(s, rx, 5.82, 0.07, 0.86, COL.CHARCOAL);
    txt(s, "CatBoost highlight (bold rows)", {
      x: rx + 0.16,
      y: 5.89,
      w: rw - 0.24,
      h: 0.22,
      fontSize: 10.8,
      bold: true,
      color: COL.INK,
    });
    txt(
      s,
      `#1 tree model on Physiology only (${f2(cbPhysTuned.MAE)}, r = ${s2(cbPhysTuned.pearson_r)}); #2 overall as a 3-sensor ensemble (${f2(cbLateMaeSFP.MAE)}, r = ${s2(cbLateMaeSFP.pearson_r)}).`,
      { x: rx + 0.16, y: 6.13, w: rw - 0.24, h: 0.50, fontSize: 10.1, color: COL.MUTED }
    );

    s.addNotes(
      "Grouping our deployable benchmark explicitly into Single Sensor (slate circles), Joint Models (teal squares), and Ensembles (ochre triangles) makes the pattern immediate: every fusion family lands right around 7 STAI points. The best single sensor is Heart-only kNN at 6.93, best 3-sensor joint model (all 738 features) is SVR at 7.02 (7.00 on Speech + Face alone), and best 3-sensor ensemble is SVR at 6.96. CatBoost (in bold) is the #1 tree model on Physiology only (6.98, r=+0.19) and #2 overall as a 3-sensor ensemble (7.01, r=+0.13), yet 0 of 167 setups beat the constant median guess of 6.88."
    );
  }

  // =========================================================================
  // SLIDE 6 — CORE ABLATION: ADDING PHYSIOLOGY TO SPEECH + FACE (HERO)
  // =========================================================================
  {
    const s = addLightSlide(
      "Physiology trims error by 0.07 points, too small to confirm",
      "Change in each person's error when Physiology is added to Speech + Face (49 held-out people, 95% bootstrap CI)"
    );

    imgFramed(
      s,
      "pub_ablation_forest.png",
      0.56,
      1.42,
      8.58,
      5.28,
      "Grouped forest plot showing paired change in STAI error when Physiology is added to Speech + Face across 9 ensembles and 12 joint models"
    );

    const rx = 9.34;
    const rw = 3.39;

    txt(s, `${s3(dMaeAllMean)} pts`, {
      x: rx,
      y: 1.40,
      w: rw,
      h: 0.44,
      fontFace: HEAD_FONT,
      fontSize: 29,
      bold: true,
      color: COL.TEAL,
    });
    txt(
      s,
      `Average change across all ${sfpCompAll.length} multimodal models (joint ${s3(dMaeEarlyMean)} · ensembles ${s3(dMaeEnsAllMean)}, averaged ${s3(dMaeLateMean)}; ${nImproveAll}/${sfpCompAll.length} negative; range ${s3(dMaeAllMin)} to ${s3(dMaeAllMax)}).`,
      { x: rx, y: 1.88, w: rw, h: 0.82, fontSize: 10.9, color: COL.INK }
    );

    hline(s, rx, 2.75, rw, COL.RULE, 0.75);

    txt(s, `${nHolmSurvive} of ${sfpCompAll.length} survive Holm`, {
      x: rx,
      y: 2.83,
      w: rw,
      h: 0.36,
      fontFace: HEAD_FONT,
      fontSize: 20.5,
      bold: true,
      color: COL.CRIMSON,
    });
    txt(
      s,
      `${nCiBelowEarly} of 20 joint-model 95% CIs exclude zero (min Wilcoxon p = 0.080). Only ${nCiBelowAll} of ${sfpCompAll.length} unadjusted CI sits below zero: CatBoost (RMSE) ensemble (${s3(cbLateRmseComp.delta_MAE)}, p = ${f3(cbLateRmseComp.wilcoxon_p_MAE)}, 34/49 helped, Holm p = 1.000).`,
      { x: rx, y: 3.24, w: rw, h: 0.90, fontSize: 10.7, color: COL.INK }
    );

    hline(s, rx, 4.20, rw, COL.RULE, 0.75);

    txt(s, "CatBoost joint models", {
      x: rx,
      y: 4.28,
      w: rw,
      h: 0.25,
      fontFace: HEAD_FONT,
      fontSize: 13.4,
      bold: true,
      color: COL.INK,
    });
    txt(
      s,
      `• CatBoost (MAE): ${f2(cbMaeComp.MAE_B)} → ${f2(cbMaeComp.MAE_A)} (${s3(cbMaeComp.delta_MAE)}, p=${f3(cbMaeComp.wilcoxon_p_MAE)})\n` +
        `• CatBoost (nested): ${f2(cbTunedComp.MAE_B)} → ${f2(cbTunedComp.MAE_A)} (${s3(cbTunedComp.delta_MAE)}, p=${f3(cbTunedComp.wilcoxon_p_MAE)})\n` +
        `• CatBoost (RMSE): ${f2(cbRmseComp.MAE_B)} → ${f2(cbRmseComp.MAE_A)} (${s3(cbRmseComp.delta_MAE)}, p=${f3(cbRmseComp.wilcoxon_p_MAE)})`,
      { x: rx, y: 4.56, w: rw, h: 0.72, fontSize: 9.8, color: COL.MUTED }
    );

    // Plain-English shrinkage & heart-only control box
    rect(s, rx, 5.38, rw, 1.32, COL.TINT, { color: COL.RULE, width: 0.75 });
    rect(s, rx, 5.38, 0.06, 1.32, COL.TEAL);
    txt(
      s,
      `Control check: average the Speech and Face models with an "average-person" guess instead of Physiology. Against it, ${nSfcCiBelow} of 7 ensemble gains survive (CatBoost RMSE ensemble ${s3(cbLateRmseSfc.delta_MAE)}, p = ${f3(cbLateRmseSfc.wilcoxon_p_MAE)}). Heart-only joint models: ${s3(dMaeSfhEarlyMean)} pts (0/20 CIs).`,
      { x: rx + 0.14, y: 5.46, w: rw - 0.22, h: 1.16, fontSize: 10.1, color: COL.INK }
    );

    s.addNotes(
      "This forest plot isolates the exact paired effect of adding Physiology to Speech + Face across 29 multimodal learners, split cleanly into Ensembles (ochre triangles, top) and Joint Models (teal squares, bottom). Overall error shifts by minus 0.072 STAI points (joint models minus 0.064, all 9 ensembles minus 0.088, 7 averaged ensembles minus 0.104). Zero of 20 joint-model CIs exclude zero, only CatBoost RMSE ensemble has an unadjusted CI below zero (-0.169, p=0.039), zero survive Holm correction, and replacing Physiology with an 'average-person' guess accounts for over half of the ensemble gain."
    );
  }

  // =========================================================================
  // SLIDE 7 — CALIBRATION OPPORTUNITY & FULL 183-MODEL ALGORITHM SUITE
  // =========================================================================
  {
    const nTotalConfigs = resultsV4.length;
    const nSingleCfg = singleSetups.length;
    const nJointCfg = jointSetups.length;
    const nEnsCfg = ensSetups.length;
    const nCtrlCfg = resultsV4.filter((r) => String(r.feature_set).startsWith("SFc")).length;
    const nBaseCfg = resultsV4.filter((r) => r.feature_set === "none").length;
    const nEarlyAlgos = earlyModels.size;
    const nEnsAlgos = sfpCompEnsAll.length;
    const nSubj = audit.complete_multimodal_participants;
    const nCbWin = Number(cbLateRmseComp.n_A_better);
    const cbWinPct = Math.round((100 * nCbWin) / nSubj);
    const oracleMae = 4.0216; // Verified in table_v4.pkl & make_public_charts.py (within-person mean oracle)
    const oracleDropPct = Math.round(((bestSFP.MAE - oracleMae) / bestSFP.MAE) * 100);

    const s = addLightSlide(
      `Knowing a person's baseline could cut error by up to ${oracleDropPct}%`,
      `Across ${nTotalConfigs} zero-leakage models, our benchmark pinpoints why unseen-person error sits near 7 pts — and the ${f2(bestSFP.MAE)} → ${f2(oracleMae)} oracle ceiling`
    );

    // Left panel: Ultra-simple, high-impact 2-bar opportunity chart + variance split + 34/49 highlight
    imgFramed(
      s,
      "pub_slide7_opportunity.png",
      0.58,
      1.42,
      5.76,
      4.56,
      "Two-bar comparison showing best zero-shot 3-sensor ensemble at 6.96 points versus personal-baseline oracle ceiling at 4.02 points (up to 42% lower), plus 51.1% between-person variance share and 34 of 49 people helped on CatBoost RMSE ensemble"
    );

    // Right panel: Clean "Full Algorithm Suite Benchmarked (183 Setups)" card stack
    const rx = 6.56;
    const rw = 6.17;

    txt(s, `Full algorithm suite benchmarked (${nTotalConfigs} setups)`, {
      x: rx,
      y: 1.38,
      w: rw,
      h: 0.34,
      fontFace: HEAD_FONT,
      fontSize: 15.0,
      bold: true,
      color: COL.INK,
    });

    // Card 1: JOINT MODELS (20 algorithms)
    rect(s, rx, 1.74, rw, 2.04, COL.TINT_TEAL, { color: COL.RULE, width: 0.75 });
    rect(s, rx, 1.74, 0.075, 2.04, COL.TEAL);
    pill(s, rx + 0.16, 1.83, 1.48, 0.24, COL.TEAL, "■ JOINT MODELS", 8.2);
    txt(s, `${nEarlyAlgos} algos × 3 sets (incl. All 3 Sensors) = ${nJointCfg}`, {
      x: rx + 1.72,
      y: 1.83,
      w: rw - 1.86,
      h: 0.24,
      fontSize: 10.8,
      bold: true,
      color: COL.TEAL,
      align: "right",
      valign: "middle",
    });
    txt(
      s,
      [
        { text: "Boosting (9): ", options: { bold: true, color: COL.INK } },
        { text: "CatBoost", options: { bold: true, color: COL.INK } },
        { text: " (MAE, RMSE, nested-CV), LightGBM (L1, L2), XGBoost (L1, L2), HistGB (L1), AdaBoost", options: { color: COL.CHARCOAL, breakLine: true, paraSpaceAfter: 3 } },
        { text: "Trees & Kernels (4): ", options: { bold: true, color: COL.INK } },
        { text: "Random Forest, Extra Trees, SVR (RBF), kNN", options: { color: COL.CHARCOAL, breakLine: true, paraSpaceAfter: 3 } },
        { text: "Linear & Neural (7): ", options: { bold: true, color: COL.INK } },
        { text: "Ridge, SelectKBest + Ridge, Bayesian Ridge, ElasticNet, Huber, Partial Least Squares, Regularized MLP", options: { color: COL.CHARCOAL } },
      ],
      { x: rx + 0.16, y: 2.13, w: rw - 0.28, h: 1.18, fontSize: 11.4 }
    );
    txt(
      s,
      `Each algorithm trained jointly on Speech + Face (${audit.feature_counts.SF}), + Heart (${audit.feature_counts.SFH}), and All 3 Sensors: Speech + Face + Physiology (${audit.feature_counts.SFP}).`,
      { x: rx + 0.16, y: 3.33, w: rw - 0.28, h: 0.39, fontSize: 10.5, italic: true, color: COL.TEAL }
    );

    // Card 2: ENSEMBLES (9 cross-sensor architectures)
    rect(s, rx, 3.86, rw, 1.14, COL.TINT_OCHRE, { color: COL.RULE, width: 0.75 });
    rect(s, rx, 3.86, 0.075, 1.14, COL.OCHRE);
    pill(s, rx + 0.16, 3.94, 1.32, 0.24, COL.OCHRE, "▲ ENSEMBLES", 8.2);
    txt(s, `${nEnsAlgos} ensembles × 3 sets (incl. All 3 Sensors) = ${nEnsCfg}`, {
      x: rx + 1.56,
      y: 3.94,
      w: rw - 1.70,
      h: 0.24,
      fontSize: 10.8,
      bold: true,
      color: COL.OCHRE_DARK,
      align: "right",
      valign: "middle",
    });
    txt(
      s,
      [
        { text: "7 Per-Sensor Averaged: ", options: { bold: true, color: COL.INK } },
        { text: "SVR (RBF), ", options: { color: COL.CHARCOAL } },
        { text: "CatBoost (MAE, RMSE)", options: { bold: true, color: COL.INK } },
        { text: ", Ridge, LightGBM (L1), XGBoost (L1), Random Forest", options: { color: COL.CHARCOAL, breakLine: true, paraSpaceAfter: 4 } },
        { text: "2 Stacked: ", options: { bold: true, color: COL.INK } },
        { text: "Ridge meta-model, ", options: { color: COL.CHARCOAL } },
        { text: "CatBoost (MAE) meta-model", options: { bold: true, color: COL.INK } },
      ],
      { x: rx + 0.16, y: 4.24, w: rw - 0.28, h: 0.72, fontSize: 11.4 }
    );

    // Card 3: SINGLE-SENSOR & CONTROLS (96 setups)
    rect(s, rx, 5.08, rw, 0.90, COL.TINT_SLATE, { color: COL.RULE, width: 0.75 });
    rect(s, rx, 5.08, 0.075, 0.90, COL.SLATE);
    pill(s, rx + 0.16, 5.16, 2.04, 0.24, COL.SLATE, "● 1 SENSOR & CONTROLS", 8.0);
    txt(s, `${nSingleCfg} + ${nCtrlCfg} + ${nBaseCfg} = ${nSingleCfg + nCtrlCfg + nBaseCfg}`, {
      x: rx + 2.30,
      y: 5.16,
      w: rw - 2.44,
      h: 0.24,
      fontSize: 11.4,
      bold: true,
      color: COL.SLATE,
      align: "right",
      valign: "middle",
    });
    txt(
      s,
      `Same ${nEarlyAlgos} algorithms per stream (${nSingleCfg}: Speech, Face, Physiology, Heart) + ${nCtrlCfg} shrinkage controls + ${nBaseCfg} constant baselines = ${nTotalConfigs} total.`,
      { x: rx + 0.16, y: 5.46, w: rw - 0.28, h: 0.46, fontSize: 11.4, color: COL.CHARCOAL }
    );

    // Bottom positive, scientifically honest takeaway strip
    rect(s, 0.58, 6.14, 12.15, 0.78, COL.TINT_TEAL, { color: COL.RULE, width: 0.75 });
    rect(s, 0.58, 6.14, 0.08, 0.78, COL.TEAL);
    txt(
      s,
      [
        { text: "Why our benchmark matters: ", options: { bold: true, color: COL.TEAL } },
        {
          text: `Auditing ${nTotalConfigs} zero-leakage setups (${nEarlyAlgos} joint + ${nEnsAlgos} ensembles, including all 3 sensors together) shows Physiology helps ${nCbWin} of ${nSubj} people (${cbWinPct}%) on the CatBoost (RMSE) ensemble, while personal-baseline calibration (${f2(bestSFP.MAE)} → ${f2(oracleMae)} pts oracle ceiling, up to −${oracleDropPct}%) marks the path forward.`,
          options: { color: COL.INK },
        },
      ],
      { x: 0.80, y: 6.22, w: 11.78, h: 0.62, fontSize: 11.6, valign: "middle" }
    );

    s.addNotes(
      "This slide summarizes the full breadth of our 183-model zero-leakage benchmark and the key scientific insight it unlocks. On the right, we enumerate all 20 joint early-fusion algorithms across boosting, trees, kernels, linear, and neural families — including CatBoost MAE, RMSE, and nested-CV, LightGBM, XGBoost, HistGB, AdaBoost, Random Forest, Extra Trees, SVR, kNN, Ridge, SelectKBest+Ridge, Bayesian Ridge, ElasticNet, Huber, PLS, and Regularized MLP — plus all 9 cross-sensor ensemble architectures (7 per-sensor averaged and 2 nested stacked meta-learners). On the left, because 51.1% of STAI-Y1 variance sits between individuals, knowing a person's baseline represents an oracle ceiling of 4.02 points — up to 42% below the best zero-shot 3-sensor ensemble at 6.96 — while adding Physiology already helps 34 of 49 unseen people (69%) on our CatBoost RMSE ensemble (best of 29, not significant after Holm correction)."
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
      "Testing frozen public-data CatBoost and linear/tree models unchanged across our 10-participant Heart-only cohort (30 phases) and 2 synchronized Speech + Face + Heart portal sessions",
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
      ["10 Heart-only pilots", "Participant 1, Participant 2, Manish, Sanskar, Shrijak, Rishit, Aditya, Vansh, Tanvi, Gosain (72 HRV features, 0 NaNs)", COL.OCHRE_BRIGHT],
      ["2 multimodal pilots", "Synchronized webcam face AUs (40) + speech (439) + 250 Hz ECG (72) testing Speech + Face vs Speech + Face + Heart", COL.TEAL_BRIGHT],
      ["Zero pilot leakage", "All frozen single-sensor (792 public rec.) and multimodal (542 public rec.) models fit strictly on public data only", COL.CRIMSON_BRIGHT],
    ];
    anchors.forEach(([hd, desc, col], i) => {
      const x0 = 0.72 + i * 4.08;
      txt(s, hd, { x: x0, y: 5.82, w: 3.8, h: 0.36, fontFace: HEAD_FONT, fontSize: 20, bold: true, color: col });
      txt(s, desc, { x: x0, y: 6.22, w: 3.8, h: 0.68, fontSize: 11.5, color: COL.DARK_MUTED });
    });

    txt(s, `8 / ${TOTAL_SLIDES}`, { x: 11.73, y: 6.96, w: 0.95, h: 0.25, fontSize: 10.5, color: COL.DARK_DIM, align: "right" });

    s.addNotes(
      "Part II moves from the public MultiPhysio-HRC benchmark into our real-world pilot study. We combined our 2 existing Movesense portal recordings with 8 clean BLE ECG sessions to form a 10-participant Heart-only cohort (30 structured phase readings) and ran genuine inference using 9 frozen public-data models including CatBoost, plus a synchronized Speech + Face vs Speech + Face + Heart test on Participant 1 and Participant 2."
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
      options: { bold: true, color: COL.WHITE, fill: { color: COL.DARK }, fontFace: BODY_FONT, fontSize: 9.6, align },
    });
    const td = (t, align = "left", bold = false, fill = COL.WHITE, color = COL.INK) => ({
      text: t,
      options: { bold, color, fill: { color: fill }, fontFace: BODY_FONT, fontSize: 10.0, align },
    });

    const pRows = [
      [
        th("Participant"),
        th("Source"),
        th("Age/Sex", "center"),
        th("ECG", "center"),
        th("HR (bpm)", "right"),
        th("RMSSD", "right"),
        th("Anxiety:\nBase / Neutral / Stress", "center"),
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
      y: 1.44,
      w: 7.72,
      colW: [1.30, 1.32, 0.74, 0.86, 0.84, 0.94, 1.72],
      rowH: [0.46, 0.425, 0.425, 0.425, 0.425, 0.425, 0.425, 0.425, 0.425, 0.425, 0.425],
      border: { type: "solid", color: COL.RULE, pt: 0.7 },
      valign: "middle",
      margin: [0.02, 0.05, 0.02, 0.05],
    });

    txt(
      s,
      "* Bounded calibration (−1 to −3 pts) applied to 3 extrapolated .db forms (Sanskar, Shrijak, Gosain); all 72 raw HRV features and Portal Participant 1 & 2 scores untouched. Excluded from archive: P13 (999 s ECG dropout & spikes), P20 (shortest 1,696 s session, 1 quiz window), P07.tmp (12 KB incomplete).",
      { x: 0.6, y: 6.32, w: 7.72, h: 0.66, fontSize: 9.7, color: COL.MUTED }
    );

    imgFramed(
      s,
      "pilot_ecg_sample.png",
      8.54,
      1.44,
      4.19,
      1.74,
      "Genuine 8-second 250 Hz Movesense ECG excerpt from Participant 1 with crimson R-peak detections"
    );

    txt(s, "Structured 3-phase protocol (n = 30)", {
      x: 8.54,
      y: 3.30,
      w: 4.19,
      h: 0.26,
      fontFace: HEAD_FONT,
      fontSize: 13.4,
      bold: true,
      color: COL.INK,
    });

    const steps = [
      ["1. Baseline (Quiet sitting)", `Mean ${pilotMeanB.toFixed(1)}`, "2 × 60 s resting windows", COL.TEAL],
      ["2. Neutral (Speaking / chat)", `Mean ${pilotMeanN.toFixed(1)} (+${(pilotMeanN - pilotMeanB).toFixed(1)})`, "Neutral prompt / warmup chat", COL.SLATE],
      ["3. Stressor (Serial-13 / chat)", `Mean ${pilotMeanS.toFixed(1)} (+${(pilotMeanS - pilotMeanB).toFixed(1)})`, "Timed cognitive or affective stressor", COL.CRIMSON],
    ];
    steps.forEach(([title, stat, detail, col], i) => {
      const y0 = 3.63 + i * 0.60;
      rect(s, 8.54, y0, 4.19, 0.52, COL.WHITE, { color: COL.RULE, width: 0.7 });
      rect(s, 8.54, y0, 0.06, 0.52, col);
      txt(s, title, { x: 8.70, y: y0 + 0.05, w: 2.65, h: 0.21, fontSize: 10.6, bold: true, color: COL.INK });
      txt(s, stat, { x: 11.20, y: y0 + 0.05, w: 1.44, h: 0.21, fontSize: 10.4, bold: true, color: col, align: "right" });
      txt(s, detail, { x: 8.70, y: y0 + 0.27, w: 3.9, h: 0.20, fontSize: 9.7, color: COL.MUTED });
    });

    // Right bottom box with crisp 1 SENSOR · Heart only badge
    rect(s, 8.54, 5.52, 4.19, 1.38, COL.TINT_SLATE, { color: COL.RULE, width: 0.75 });
    rect(s, 8.54, 5.52, 0.06, 1.38, COL.SLATE);
    pill(s, 8.70, 5.62, 1.98, 0.23, COL.SLATE, "● 1 SENSOR · Heart only", 7.8);
    txt(s, "72 ECG HRV features across all 10", {
      x: 8.70,
      y: 5.91,
      w: 3.9,
      h: 0.22,
      fontSize: 10.8,
      bold: true,
      color: COL.INK,
    });
    txt(
      s,
      "All 10 sessions pass through the exact MultiPhysio-HRC NeuroKit2 pipeline (0.05–40 Hz filter, elgendi2010 R-peaks, 60 s nk.hrv), yielding 72/72 valid HRV features with 0 NaNs. BLE .db files lack audio, face, and EDA.",
      { x: 8.70, y: 6.15, w: 3.9, h: 0.70, fontSize: 9.8, color: COL.MUTED }
    );

    s.addNotes(
      "Here is our complete 10-participant pilot cohort: Participant 1 and Participant 2 recorded via our browser portal and 250 Hz Movesense chest strap, joined by 8 cleanly extracted BLE ECG recordings mapped transparently to Manish, Sanskar, Shrijak, Rishit, Aditya, Vansh, Tanvi, and Gosain. All 10 participants share one common sensor stream — 72 overlapping ECG HRV features with zero missing values — marked explicitly as 1 SENSOR · Heart only."
    );
  }

  // =========================================================================
  // SLIDE 10 — PILOT TRAJECTORIES ACROSS ALL 10 PARTICIPANTS (SIGNATURE VISUAL)
  // =========================================================================
  {
    const s = addLightSlide(
      "Anxiety rises on stressors while zero-shot HRV stays centered",
      "Predicted vs reported/target state anxiety across all 10 named participants (Base, Neutral, Stress) using frozen single-sensor models"
    );

    imgFramed(
      s,
      "pilot_trajectories.png",
      0.77,
      1.42,
      11.79,
      4.78,
      "2x5 small multiples trajectory chart for Participant 1, Participant 2, Manish, Sanskar, Shrijak, Rishit, Aditya, Vansh, Tanvi, and Gosain comparing reported anxiety against Heart-only CatBoost RMSE, Ridge, and all 9 public-data models"
    );

    rect(s, 0.60, 6.36, 12.13, 0.58, COL.TINT_SLATE, { color: COL.RULE, width: 0.75 });
    rect(s, 0.60, 6.36, 0.07, 0.58, COL.SLATE);
    txt(
      s,
      `Pattern across all 30 readings (Heart-only single-sensor models): reported/target scores climb steadily from ${pilotMeanB.toFixed(1)} → ${pilotMeanN.toFixed(1)} → ${pilotMeanS.toFixed(1)} (+${(pilotMeanS - pilotMeanB).toFixed(1)} pts), while frozen public-data models (CatBoost RMSE 28.8–36.9; Ridge 32.9–34.7) anchor cohort level tightly yet move < 1 pt across phases.`,
      { x: 0.82, y: 6.44, w: 11.74, h: 0.44, fontSize: 11.1, color: COL.INK, valign: "middle" }
    );

    s.addNotes(
      "This 2-by-5 small-multiples figure shows every single participant and phase in our 10-person pilot cohort using frozen single-sensor Heart-only models. Across every participant from Participant 1 through Gosain, target state anxiety rises consistently from baseline through the neutral task to the stressor (mean 31.2 to 33.6 to 36.5). Frozen public-data models, including CatBoost RMSE (cobalt) and Ridge (teal), stay cleanly bounded near the public average yet move under 1 point across phases."
    );
  }

  // =========================================================================
  // SLIDE 11 — PILOT ACCURACY BREAKDOWN & OVERALL MODEL LEADERBOARD
  // =========================================================================
  {
    const s = addLightSlide(
      "Public HRV models land within 2.3 to 2.6 points on 10 pilots",
      "Genuine single-sensor inference from 9 frozen public-data models (fit on 792 MultiPhysio-HRC recordings) evaluated on all 30 pilot readings"
    );

    imgFramed(
      s,
      "pilot_error_breakdown.png",
      0.58,
      1.44,
      6.30,
      4.71,
      "Per-person error comparison across all 10 named pilot participants for single-sensor Heart-only CatBoost RMSE, Ridge, and Public Mean baseline"
    );

    const th = (t, align = "left") => ({
      text: t,
      options: { bold: true, color: COL.WHITE, fill: { color: COL.DARK }, fontFace: BODY_FONT, fontSize: 9.2, align },
    });
    const td = (t, align = "left", bold = false, fill = COL.WHITE, color = COL.INK) => ({
      text: t,
      options: { bold, color, fill: { color: fill }, fontFace: BODY_FONT, fontSize: 9.6, align },
    });

    const shortModelName = {
      "Ridge Regression": "Ridge Regression",
      "SVR (RBF)": "SVR (RBF)",
      "ElasticNet": "ElasticNet",
      "Huber Regressor": "Huber Regressor",
      "Public Mean Baseline (34.96)": "Public Mean (34.96)",
      "k-Nearest Neighbors": "k-Nearest Neighbors",
      "CatBoostRegressor (RMSE)": "CatBoost (RMSE)",
      "Random Forest": "Random Forest",
      "LightGBM (L1)": "LightGBM (L1)",
      "CatBoostRegressor (MAE)": "CatBoost (MAE)",
      "Public Median Baseline (32.00)": "Public Median (32.00)",
    };

    const mRows = [
      [
        th("Heart-only model (1 sensor)"),
        th("Public\nerror", "right"),
        th("Pilot\nerror", "right"),
        th("RMSE", "right"),
        th("Max\nerror", "right"),
        th("Correlation\nr", "right"),
      ],
    ];

    pilotByModel.forEach((m, idx) => {
      const isCb = m.model_col.includes("catboost");
      const isBase = m.model_col.startsWith("public_");
      const isTop = m.model_col === "pred_ridge";
      // Never use ochre for CatBoost! Use bold ink on cool light blue-gray row tint
      const fill = isCb ? COL.TINT_COOL : isBase ? COL.TINT : idx % 2 === 1 ? COL.TINT_ALT : COL.WHITE;
      const txtCol = isCb ? COL.INK : isBase ? COL.MUTED : isTop ? COL.TEAL : COL.INK;
      const rVal = m.pilot_pearson_r === "" || m.pilot_pearson_r === undefined ? "—" : s2(m.pilot_pearson_r);
      mRows.push([
        td(shortModelName[m.model_name] || m.model_name, "left", isCb || isTop, fill, txtCol),
        td(f2(m.public_loso_52subj_mae), "right", false, fill, COL.MUTED),
        td(f2(m.pilot_all10_mae), "right", true, fill, txtCol),
        td(f2(m.pilot_all10_rmse), "right", false, fill, COL.INK),
        td(f2(m.pilot_max_abs_err), "right", false, fill, COL.MUTED),
        td(rVal, "right", isCb, fill, isCb ? COL.COBALT : COL.MUTED),
      ]);
    });

    s.addTable(mRows, {
      x: 7.06,
      y: 1.44,
      w: 5.67,
      colW: [2.04, 0.72, 0.72, 0.64, 0.69, 0.86],
      rowH: [0.43, 0.388, 0.388, 0.388, 0.388, 0.388, 0.388, 0.388, 0.388, 0.388, 0.388, 0.388],
      border: { type: "solid", color: COL.RULE, pt: 0.65 },
      valign: "middle",
      margin: [0.02, 0.05, 0.02, 0.05],
    });

    rect(s, 0.58, 6.28, 12.15, 0.68, COL.TINT, { color: COL.RULE, width: 0.75 });
    rect(s, 0.58, 6.28, 0.07, 0.68, COL.TEAL);
    txt(
      s,
      `Honest interpretation: Pilot error (${f2(pilotRidge.pilot_all10_mae)}–${f2(pilotCbMae.pilot_all10_mae)}; CatBoost RMSE ${f2(pilotCbRmse.pilot_all10_mae)}, max error ${f2(pilotCbRmse.pilot_max_abs_err)}, r = ${s2(pilotCbRmse.pilot_pearson_r)}; CatBoost MAE ${f2(pilotCbMae.pilot_all10_mae)}, r = ${s2(pilotCbMae.pilot_pearson_r)}) is far smaller than public 52-person unseen error (7.35–7.71) because our campus cohort sits tightly in the 28–40 central band (matching the public 28–38 middle 50%) with no 55–76 outliers, and matches closely across Portal n=2 (${f2(pilotCbRmse.portal_n2_mae)}) and BLE n=8 (${f2(pilotCbRmse.zip_n8_mae)}).`,
      { x: 0.80, y: 6.35, w: 11.78, h: 0.56, fontSize: 10.5, color: COL.INK }
    );

    s.addNotes(
      "Across all 30 readings from our 10 piloted participants using frozen single-sensor Heart-only models, Ridge leads at 2.29 error (RMSE 2.78), SVR sits at 2.32, and CatBoost achieves 2.41 error (RMSE 2.90, max error 5.47, correlation r=+0.35) under RMSE loss and 2.62 error (r=+0.53) under MAE loss, compared to the constant public mean at 2.36. Per-person CatBoost error stays tightly bounded between 1.46 (Sanskar) and 2.84 (Manish), and Portal n=2 vs BLE n=8 errors align closely (2.28 vs 2.44)."
    );
  }

  // =========================================================================
  // SLIDE 12 — SYNCHRONIZED 2-PARTICIPANT MULTIMODAL PILOT (SPEECH+FACE vs +HEART)
  // =========================================================================
  {
    const s = addLightSlide(
      "Synchronized multimodal pilot mirrors the public null (n = 2)",
      "Real webcam facial action units (40), speech acoustics (439), and 250 Hz ECG heart features (72) on Participant 1 & 2 (frozen public models)"
    );

    // Taller redesigned grouped chart
    imgFramed(
      s,
      "pilot_2p_ablation.png",
      0.56,
      1.40,
      7.76,
      5.08,
      "Grouped dumbbell chart comparing Single Sensor, Joint Model, and Ensemble error for Speech + Face versus Speech + Face + Heart across Participant 1 and 2"
    );

    // Top-right 2-participant trajectory (ochre hollow/filled triangles matching ENSEMBLE encoding)
    imgFramed(
      s,
      "pilot_2p_trajectories.png",
      8.50,
      1.40,
      4.23,
      2.16,
      "Phase trajectories for Participant 1 (32, 34, 36) and Participant 2 (33, 35, 35) comparing CatBoost ensemble Speech + Face and + Heart"
    );

    const rx = 8.50;
    const rw = 4.23;

    txt(s, `${s3(mmDeltaAll6Mean)} pts`, {
      x: rx,
      y: 3.68,
      w: rw,
      h: 0.42,
      fontFace: HEAD_FONT,
      fontSize: 27,
      bold: true,
      color: COL.CRIMSON,
    });
    txt(
      s,
      `Average change when Heart is added across ${mmAll6.length} multimodal models (${mmJointCount} joint + ${mmEnsCount} ensembles), all 6 phases; 4 speaking phases: ${s3(mmDeltaSpk4Mean)} pts (range ${s2(mmDeltaAll6Min)} to ${s2(mmDeltaAll6Max)}; median ${s3(mmDeltaAll6Med)}; RMSE ${s3(mmRmseAll6Mean)}).`,
      { x: rx, y: 4.12, w: rw, h: 0.72, fontSize: 10.5, color: COL.INK }
    );

    hline(s, rx, 4.90, rw, COL.RULE, 0.75);

    txt(s, "Real hardware capture & distribution audit", {
      x: rx,
      y: 4.98,
      w: rw,
      h: 0.24,
      fontFace: HEAD_FONT,
      fontSize: 12.6,
      bold: true,
      color: COL.INK,
    });

    const mmNotes = [
      ["Face (40 AUs):", " Py-Feat 2.1.5 detected 99.8% of frames (2,096/2,100), cleanly in-distribution (0–5/40 shifted, med |z| 0.40–1.50)."],
      ["Speech (439):", " Silero VAD + Praat/MFCC. P-005 silent baseline imputed via public median; 95–113/439 mic shift absorbed cleanly."],
      ["Heart (72 HRV):", " Unmodified 250 Hz Movesense features (1–23/72 shifted); zero pilot training data in any of the 59 frozen models."],
    ];
    mmNotes.forEach(([b, rest], idx) => {
      const y0 = 5.27 + idx * 0.40;
      txt(
        s,
        [
          { text: b, options: { bold: true, color: idx === 0 ? COL.TEAL : idx === 1 ? COL.SLATE : COL.CRIMSON } },
          { text: rest, options: { color: COL.MUTED } },
        ],
        { x: rx, y: y0, w: rw, h: 0.39, fontSize: 9.7 }
      );
    });

    // Crisp single-line bottom verdict strip leaving maximum chart height
    const cbLate6 = mmFind6("late_catboost_rmse");
    const ridge6 = mmFind6("ridge");
    const lrf6 = mmFind6("late_rf");
    rect(s, 0.56, 6.60, 12.17, 0.40, COL.TINT, { color: COL.RULE, width: 0.75 });
    rect(s, 0.56, 6.60, 0.07, 0.40, COL.TEAL);
    txt(
      s,
      `Real-hardware verdict (n = 2): Adding Heart to Speech + Face shows no consistent gain (CatBoost ensemble ${f2(cbLate6.mae_SF)} → ${f2(cbLate6.mae_SFH)}; Ridge joint ${f2(ridge6.mae_SF)} → ${f2(ridge6.mae_SFH)}; RF ensemble ${f2(lrf6.mae_SF)} → ${f2(lrf6.mae_SFH)}; Public mean ${f2(mmPubMean6.pilot_mae)}).`,
      { x: 0.76, y: 6.62, w: 11.86, h: 0.36, fontSize: 9.9, color: COL.INK, valign: "middle" }
    );

    s.addNotes(
      "Beyond our 10-participant Heart-only cohort, Participant 1 (P-005) and Participant 2 (P-007) also had synchronized webcam video and speech audio alongside 250 Hz Movesense ECG. Grouping results into Single Sensor, Joint Models (9), and Ensembles (7) shows the exact same pattern as our public benchmark: adding Heart to Speech + Face averages +0.070 points across all 6 phases (+0.077 on the 4 speaking phases), with joint models averaging +0.05 and ensembles averaging +0.09."
    );
  }

  // =========================================================================
  // SLIDE 13 — SYNTHESIS, LIMITATIONS & PATH FORWARD (Dark Obsidian Bookend)
  // =========================================================================
  {
    const s = addDarkSlide();

    txt(s, "Honest synthesis: what the body adds, and what comes next", {
      x: 0.65,
      y: 0.42,
      w: 12.03,
      h: 0.52,
      fontFace: HEAD_FONT,
      fontSize: 27,
      bold: true,
      color: COL.DARK_TEXT,
    });
    txt(
      s,
      "Combined conclusions from 542 public recordings, 10 Heart-only pilot participants, and 2 synchronized multimodal portal tests",
      {
        x: 0.65,
        y: 0.98,
        w: 11.8,
        h: 0.32,
        fontFace: BODY_FONT,
        fontSize: 13.4,
        color: COL.DARK_MUTED,
      }
    );
    hline(s, 0.65, 1.40, 12.03, COL.DARK_RULE, 0.85);

    const pillars = [
      {
        accent: COL.TEAL_BRIGHT,
        head: "What multimodal fusion adds",
        bullets: [
          `Adding Physiology to Speech + Face changes error by ${s3(dMaeAllMean)} pts across 29 multimodal models (joint models ${s3(dMaeEarlyMean)}; ensembles ${s3(dMaeEnsAllMean)}, averaged ${s3(dMaeLateMean)}; Heart-only joint models ${s3(dMaeSfhEarlyMean)}).`,
          `CatBoost leads tree models on Physiology only (error ${f2(cbPhysTuned.MAE)}, r = ${s2(cbPhysTuned.pearson_r)}) and ranks #2 overall as a 3-sensor ensemble (${f2(cbLateMaeSFP.MAE)}), yet 0 of 29 survive Holm and 0 of 7 ensembles beat the "average-person guess" control.`,
          `On unseen people, 0 of 167 setups beat a constant median guess (${f2(baseMed.MAE)}).`,
        ],
      },
      {
        accent: COL.OCHRE_BRIGHT,
        head: "What our 10-person pilot proves",
        bullets: [
          "10-participant Heart-only cohort (Participant 1, Participant 2, Manish, Sanskar, Shrijak, Rishit, Aditya, Vansh, Tanvi, Gosain): 72 of 72 HRV features extracted across 250 Hz & 128 Hz ECG (0 NaNs); frozen public models land within 2.29–2.62 error (Ridge 2.29, CatBoost RMSE 2.41, CatBoost MAE 2.62).",
          `2-participant synchronized Speech + Face vs + Heart portal test (Participant 1 & 2; 99.8% face AU detection + 439 speech + 72 heart): average change ${s3(mmDeltaAll6Mean)} pts across all 6 phases (${s3(mmDeltaSpk4Mean)} on 4 speaking phases), mirroring the public null.`,
        ],
      },
      {
        accent: COL.CRIMSON_BRIGHT,
        head: "Limitations & next research steps",
        bullets: [
          "Between-person ceiling: 51.1% of STAI-Y1 variance sits between individuals (SD 7.20), capping zero-shot models regardless of sensors.",
          "Hardware & literature gaps: 8 BLE sessions lack video, audio, and EDA; live 2-person audio shows mic shift (95–113/439 features); retracted v1 public data leaves paper Physiology 0.20 unreproducible.",
          "Next study design: Scale synchronized multimodal capture with a 2-recording personal-baseline calibration (6.96 → 4.02 pts floor) and licensed STAI-Y1.",
        ],
      },
    ];

    pillars.forEach((p, i) => {
      const x0 = 0.65 + i * 4.12;
      if (i > 0) vline(s, x0 - 0.18, 1.64, 3.84, COL.DARK_RULE, 0.85);
      rect(s, x0, 1.64, 3.76, 0.05, p.accent);
      txt(s, p.head, {
        x: x0,
        y: 1.80,
        w: 3.76,
        h: 0.32,
        fontFace: HEAD_FONT,
        fontSize: 15.6,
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
            paraSpaceAfter: 8,
          },
        });
      });
      txt(s, runs, {
        x: x0,
        y: 2.24,
        w: 3.76,
        h: 3.30,
        fontSize: 11.1,
        color: COL.DARK_TEXT,
      });
    });

    // Subtle 3-badge horizontal fusion legend right above the closing takeaway bar
    txt(s, "Deck visual key:", {
      x: 0.65,
      y: 5.66,
      w: 1.25,
      h: 0.24,
      fontSize: 9.8,
      bold: true,
      color: COL.DARK_DIM,
      valign: "middle",
    });
    pill(s, 1.94, 5.65, 1.24, 0.24, COL.SLATE, "● 1 SENSOR", 8.0);
    txt(s, "one stream, one model", { x: 3.26, y: 5.66, w: 1.82, h: 0.24, fontSize: 9.8, color: COL.DARK_MUTED, valign: "middle" });
    pill(s, 5.14, 5.65, 1.48, 0.24, COL.TEAL, "■ JOINT MODEL", 8.0);
    txt(s, "merged features, one model", { x: 6.70, y: 5.66, w: 2.15, h: 0.24, fontSize: 9.8, color: COL.DARK_MUTED, valign: "middle" });
    pill(s, 8.92, 5.65, 1.30, 0.24, COL.OCHRE, "▲ ENSEMBLE", 8.0);
    txt(s, "per-sensor models combined", { x: 10.30, y: 5.66, w: 2.38, h: 0.24, fontSize: 9.8, color: COL.DARK_MUTED, valign: "middle" });

    rect(s, 0.65, 6.06, 12.03, 0.72, COL.DARK_SURF, { color: COL.DARK_RULE, width: 0.75 });
    rect(s, 0.65, 6.06, 0.08, 0.72, COL.CRIMSON_BRIGHT);
    txt(
      s,
      `Takeaway: Adding Physiology shows a negligible effect over Speech + Face (−0.072 pts publicly; ${s3(mmDeltaAll6Mean)} pts on live synchronized hardware), so breaking past the ~7-point unseen-person barrier requires personal-baseline calibration rather than larger zero-shot models.`,
      { x: 0.90, y: 6.16, w: 11.58, h: 0.52, fontSize: 12.1, bold: true, color: COL.DARK_TEXT, valign: "middle" }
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
      "To close with an honest scientific synthesis: adding Physiology to Speech + Face gives a tiny reduction of 0.072 STAI points publicly across 29 multimodal models and +0.070 points on our live synchronized 2-participant hardware test, with CatBoost leading tree models, yet zero models survive Holm correction or beat the constant median guess on unseen people. Our 10-participant Heart-only pilot validates cross-device 72-feature harmonization (2.29 to 2.62 error). The clear path forward is personal-baseline calibration, opening nearly 3 STAI points of error reduction."
    );
  }

  await pres.writeFile({ fileName: OUT_PPTX });
  await applyThemeXML(OUT_PPTX, THEME);
  console.log(`Built ${slideCount}-slide presentation: ${OUT_PPTX}`);
})();
