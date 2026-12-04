// Undervisited Radar — rank the next Roblox breakout.
//
// Reads one snapshot (/input/<id>.in, or $MAKEFUN_INPUT_DIR) and writes a
// ranked shortlist of at most 10 eligible game ids to /output/<id>.out
// (or $MAKEFUN_OUTPUT_DIR).
//
// Method: two logistic scorers trained on the 12 public practice snapshots
// (fitted offline; weights below are the fitted constants).
//   * "mean" scorer: level + exponential projection against the 100k target,
//     live-window growth, recent trend, spike penalty, favorites share,
//     session length, age, up-day share, last-day jump, week drift.
//   * "median" scorer: spike-robust (median) level and growth, a smoothed
//     log-trend, spike / last-day-spike / noise-around-trend penalties, the
//     same staying-power signals, and a projection from the robust level.
// Their probabilities are averaged. The week kind is read off the
// established games (visits >= 25k): their median last3/first3 ratio tells
// whether the platform is drifting down (dead week: answer empty), quiet,
// normal or viral — and how many picks the week can support (3 / 6 / 10,
// the breakout counts the rules give per kind). A small probability floor
// drops hopeless picks.
//
// Deterministic, no network, no randomness. Runs in well under a second.

import * as fs from "node:fs";
import * as path from "node:path";

// ---------------------------------------------------------------- helpers

function avg(xs: number[]): number {
  if (xs.length === 0) return 0;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function clamp(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, x));
}

// Least-squares slope of y against 0..n-1.
function trendSlope(y: number[]): number {
  const n = y.length;
  if (n < 2) return 0;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += i; sy += y[i]; sxx += i * i; sxy += i * y[i];
  }
  const den = n * sxx - sx * sx;
  return den === 0 ? 0 : (n * sxy - sx * sy) / den;
}

function sigmoid(z: number): number {
  const c = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-c));
}

// ------------------------------------------------------------------- types

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Week {
  drift: number; // established games' median last3/first3 ratio
  kind: "dead" | "quiet" | "normal" | "viral";
}

function describeWeek(games: Game[]): Week {
  const big = games.filter((g) => g.visits >= 25000);
  const ratios = big.map(
    (g) => (avg(g.daily_visits.slice(-3)) + 1) / (avg(g.daily_visits.slice(0, 3)) + 1),
  );
  const drift = median(ratios);
  const kind =
    drift < 0.84 ? "dead" : drift < 0.95 ? "quiet" : drift < 1.2 ? "normal" : "viral";
  return { drift, kind };
}

// ------------------------------------------------------- mean-based signals
// Level from arithmetic means; growth from the live window (days with
// visits > 0), so fresh launches are not divided by their pre-release zeros.

function meanSignals(g: Game, week: Week): number[] {
  const d = g.daily_visits;
  const live = d.filter((v) => v > 0);
  const last3 = avg(d.slice(-3));
  const last7 = avg(d.slice(-7));
  const medLast3 = median(d.slice(-3));
  const peak = Math.max(...d);
  const logDays = d.map((v) => Math.log(v + 1));
  const slope7 = trendSlope(logDays.slice(-7));
  const slopeLive =
    live.length >= 3 ? trendSlope(live.map((v) => Math.log(v + 1))) : 0;
  const firstLive = live.length >= 3 ? avg(live.slice(0, 3)) : 0;
  const lastLive = live.length >= 3 ? avg(live.slice(-3)) : last3;
  // Exponential projection: recent level carried forward 30 days at the
  // recent log-trend, capped so a hot week cannot explode the forecast.
  const gCap = clamp(slope7, -0.05, 0.12);
  let projected = g.visits;
  for (let t = 1; t <= 30; t++) projected += last3 * Math.exp(gCap * t);
  const need = Math.max(1, 100000 - g.visits);
  let upDays = 0;
  for (let i = 1; i < d.length; i++) if (d[i] > d[i - 1]) upDays++;
  return [
    clamp(Math.log1p(last3), 0, 10),
    clamp(Math.log((projected + 1) / 100000), -6, 1),
    clamp(Math.log((last3 + 1) / (need / 30 + 1)), -6, 4),
    clamp(Math.log((lastLive + 1) / (firstLive + 1)), -2, 4),
    clamp(slopeLive * Math.max(1, live.length), -4, 6),
    clamp(slope7 * 7, -3, 4),
    clamp(Math.log((peak + 1) / (medLast3 + 1)), 0, 4),
    clamp(g.favorites / Math.max(1, g.visits), 0, 0.5),
    clamp(g.avg_session_min / 10, 0, 3),
    clamp(Math.log(Math.max(1, g.days_since_release)), 0, 8),
    upDays / 13,
    clamp(Math.log((d[d.length - 1] + 1) / (last7 + 1)), -3, 3),
    clamp(week.drift, 0.3, 2),
  ];
}

// ----------------------------------------------------- median-based signals
// Same ideas, but every level/growth quantity uses medians so a single
// spike day cannot carry a game. Adds a smoothed log-trend (slope of a
// 3-day rolling median) and the noise of the daily series around its
// log-linear fit — steady ramps score, spiky series do not.

function medianSignals(g: Game, week: Week): number[] {
  const d = g.daily_visits;
  const live = d.filter((v) => v > 0);
  const medLast3 = median(d.slice(-3));
  const medLast5 = median(d.slice(-5));
  const firstLiveMed = live.length >= 3 ? median(live.slice(0, 3)) : 0;
  const lastLiveMed = live.length >= 3 ? median(live.slice(-3)) : medLast3;
  const peak = Math.max(...d);
  const beforeLast = median(d.slice(0, -1).slice(-6));
  const logDays = d.map((v) => Math.log(v + 1));
  const rolling: number[] = [];
  for (let i = 0; i + 3 <= d.length; i++) rolling.push(median(logDays.slice(i, i + 3)));
  const smoothSlope = trendSlope(rolling);
  const slope7 = trendSlope(logDays.slice(-7));
  // Noise around the log-linear fit.
  const n = logDays.length;
  const sl = trendSlope(logDays);
  const icept = avg(logDays) - sl * ((n - 1) / 2);
  let sq = 0;
  for (let i = 0; i < n; i++) sq += (logDays[i] - (icept + sl * i)) ** 2;
  const noise = Math.sqrt(sq / Math.max(1, n));
  const gCap = clamp(smoothSlope, -0.05, 0.12);
  let projected = g.visits;
  for (let t = 1; t <= 30; t++) projected += medLast3 * Math.exp(gCap * t);
  const need = Math.max(1, 100000 - g.visits);
  let upDays = 0;
  for (let i = 1; i < d.length; i++) if (d[i] > d[i - 1]) upDays++;
  return [
    clamp(Math.log1p(medLast3), 0, 10),
    clamp(Math.log1p(medLast5), 0, 10),
    clamp(Math.log((lastLiveMed + 1) / (firstLiveMed + 1)), -2, 4),
    clamp(smoothSlope * 12, -3, 5),
    clamp(slope7 * 7, -3, 4),
    clamp(Math.log((peak + 1) / (medLast3 + 1)), 0, 5),
    clamp(Math.log((d[d.length - 1] + 1) / (beforeLast + 1)), -3, 4),
    clamp(noise, 0, 2),
    clamp(g.favorites / Math.max(1, g.visits), 0, 0.5),
    clamp(g.avg_session_min / 10, 0, 3),
    clamp(Math.log(Math.max(1, g.days_since_release)), 0, 8),
    clamp(Math.log((projected + 1) / 100000), -6, 1),
    clamp(Math.log((medLast3 + 1) / (need / 30 + 1)), -6, 4),
    upDays / 13,
    clamp(week.drift, 0.3, 2),
    g.days_since_release <= 14 ? 1 : 0,
  ];
}

// ------------------------------------------------------------- fitted models
// Logistic weights fitted offline on the 12 public practice snapshots
// (leave-one-snapshot-out total 6.70/12, 8/12 weeks at bar 0.4; in-sample
// 7.07/12, 9/12). Standardised space: p = sigmoid(b + sum w_j (x_j-mu_j)/sd_j).

const MEAN_MODEL = {
  w: [0.2795, 0.5406, 0.2821, 0.0597, 0.3503, -0.3237, -0.1381, 0.3603, 0.284, -0.6534, 0.2952, 0.4155, 0.5962],
  b: -4.2962,
  mu: [4.7122, -1.8853, -3.3066, 0.4123, 0.2215, 0.7338, 0.6377, 0.0525, 1.3718, 3.5728, 0.4095, 0.1027, 1.006],
  sd: [1.5461, 1.6581, 1.5272, 1.1857, 0.999, 1.6679, 0.8, 0.0298, 0.7252, 1.5817, 0.1732, 0.596, 0.212],
};

const MEDIAN_MODEL = {
  w: [-0.1496, 0.2577, 0.183, 0.1183, 0.1823, 0.3986, 0.1927, -0.4101, 0.3616, 0.2888, -0.8351, 0.5146, 0.3436, 0.5287, 0.627, 0.0384],
  b: -4.1099,
  mu: [4.5684, 4.3511, 0.2889, 1.138, 0.7338, 0.6563, 0.4821, 0.5775, 0.0525, 1.3718, 3.5728, -1.8539, -3.4024, 0.4095, 1.006, 0.268],
  sd: [1.6632, 1.8094, 1.0392, 1.9282, 1.6679, 0.8843, 1.3052, 0.6198, 0.0298, 0.7252, 1.5817, 1.7731, 1.5406, 0.1732, 0.212, 0.4429],
};

interface Fitted {
  w: number[];
  b: number;
  mu: number[];
  sd: number[];
}

function probability(model: Fitted, x: number[]): number {
  let z = model.b;
  for (let j = 0; j < x.length; j++) {
    z += model.w[j] * ((x[j] - model.mu[j]) / model.sd[j]);
  }
  return sigmoid(z);
}

// -------------------------------------------------------------------- ranking

const PICKS_PER_KIND: Record<Week["kind"], number> = {
  dead: 0,
  quiet: 3,
  normal: 6,
  viral: 10,
};
const PROB_FLOOR = 0.05;

function rankSnapshot(snapshot: { games: Game[] }): string[] {
  const week = describeWeek(snapshot.games);
  const limit = PICKS_PER_KIND[week.kind];
  if (limit === 0) return [];
  const scored = snapshot.games
    .filter((g) => g.visits < 25000)
    .map((g) => {
      const pMean = probability(MEAN_MODEL, meanSignals(g, week));
      const pMed = probability(MEDIAN_MODEL, medianSignals(g, week));
      return { id: g.id, p: (pMean + pMed) / 2 };
    })
    .sort((a, b) => b.p - a.p);
  return scored
    .filter((s) => s.p > PROB_FLOOR)
    .slice(0, limit)
    .map((s) => s.id);
}

// ----------------------------------------------------------------------- io

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  const inFiles = fs
    .readdirSync(inDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  if (inFiles.length === 0) throw new Error(`no .in file in ${inDir}`);
  const inFile = inFiles[0];
  const caseId = inFile.replace(/\.in$/, "");
  const raw = fs.readFileSync(path.join(inDir, inFile), "utf8");
  const snapshot = JSON.parse(raw) as { games: Game[] };
  const ranked = rankSnapshot(snapshot);
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(
    path.join(outDir, `${caseId}.out`),
    JSON.stringify({ ranked }) + "\n",
    "utf8",
  );
}

main();
