import { NextResponse } from "next/server";
import snapshot from "@/lib/cohort-snapshot.json";

function categorizeScore(score: number): string {
  if (score >= 85) return "Excellent";
  if (score >= 70) return "Good";
  if (score >= 50) return "Average";
  return "Needs Improvement";
}

export async function POST(req: Request) {
  try {
    const body = await req.json();
    const vals = [
      Number(body.attendance),
      Number(body.study_hours),
      Number(body.assignment_avg),
      Number(body.previous_score),
    ];
    if (vals.some((v) => Number.isNaN(v))) {
      return NextResponse.json({ detail: "All predictor inputs must be numbers." }, { status: 422 });
    }
    if (vals[0] < 0 || vals[0] > 100 || vals[1] < 0 || vals[1] > 24 || vals[2] < 0 || vals[2] > 100 || vals[3] < 0 || vals[3] > 100) {
      return NextResponse.json({ detail: "Inputs out of valid domain range." }, { status: 422 });
    }

    const { mean, scale, coef, intercept, rmse } = snapshot.model_weights;
    let raw = intercept;
    for (let i = 0; i < 4; i++) {
      raw += ((vals[i] - mean[i]) / scale[i]) * coef[i];
    }
    const predicted = Math.round(Math.min(100, Math.max(0, raw)) * 10) / 10;
    const rangeLow = Math.round(Math.max(0, predicted - rmse) * 10) / 10;
    const rangeHigh = Math.round(Math.min(100, predicted + rmse) * 10) / 10;

    return NextResponse.json({
      predicted_score: predicted,
      category: categorizeScore(predicted),
      range_low: rangeLow,
      range_high: rangeHigh,
      rmse: Math.round(rmse * 10) / 10,
      disclaimer: snapshot.overview.disclaimer,
    });
  } catch {
    return NextResponse.json({ detail: "Invalid JSON payload." }, { status: 400 });
  }
}
