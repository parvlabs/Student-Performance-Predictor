import { NextResponse } from "next/server";
import snapshot from "@/lib/cohort-snapshot.json";

const REQUIRED = ["attendance", "study_hours", "assignment_avg", "previous_score", "final_score"] as const;

function categorize(score: number): string {
  if (score >= 85) return "Excellent";
  if (score >= 70) return "Good";
  if (score >= 50) return "Average";
  return "Needs Improvement";
}

export async function POST(req: Request) {
  try {
    const form = await req.formData();
    const file = form.get("file");
    if (!(file instanceof File)) {
      return NextResponse.json({ detail: "No CSV file provided." }, { status: 400 });
    }
    if (file.size > 5 * 1024 * 1024) {
      return NextResponse.json({ detail: "Uploaded CSV exceeds the 5 MB size limit." }, { status: 413 });
    }

    const text = await file.text();
    const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) {
      return NextResponse.json({ detail: "Uploaded CSV file is empty." }, { status: 400 });
    }

    const headers = lines[0].split(",").map((h) => h.trim());
    const missing = REQUIRED.filter((col) => !headers.includes(col));
    if (missing.length > 0) {
      return NextResponse.json(
        { detail: `Missing required column(s): ${missing.join(", ")}.` },
        { status: 400 }
      );
    }

    const idx = Object.fromEntries(headers.map((h, i) => [h, i]));
    const { mean, scale, coef, intercept, rmse } = snapshot.model_weights;
    const students = [];

    for (let r = 1; r < lines.length; r++) {
      const cols = lines[r].split(",").map((c) => c.trim());
      const att = Number(cols[idx.attendance]);
      const study = Number(cols[idx.study_hours]);
      const assign = Number(cols[idx.assignment_avg]);
      const prev = Number(cols[idx.previous_score]);
      const fin = Number(cols[idx.final_score]);

      if ([att, study, assign, prev, fin].some((v) => Number.isNaN(v))) {
        return NextResponse.json({ detail: `Row ${r + 1} contains non-numeric values.` }, { status: 400 });
      }
      if (att < 0 || att > 100 || study < 0 || study > 24 || assign < 0 || assign > 100 || prev < 0 || prev > 100 || fin < 0 || fin > 100) {
        return NextResponse.json({ detail: `Row ${r + 1} has values outside valid ranges.` }, { status: 400 });
      }

      const rawPred =
        intercept +
        ((att - mean[0]) / scale[0]) * coef[0] +
        ((study - mean[1]) / scale[1]) * coef[1] +
        ((assign - mean[2]) / scale[2]) * coef[2] +
        ((prev - mean[3]) / scale[3]) * coef[3];
      const pred = Math.round(Math.min(100, Math.max(0, rawPred)) * 10) / 10;

      students.push({
        student_id: idx.student_id !== undefined ? cols[idx.student_id] || `ROW${r}` : `ROW${r}`,
        attendance: att,
        study_hours: study,
        assignment_avg: assign,
        previous_score: prev,
        final_score: fin,
        predicted_score: pred,
        range_low: Math.round(Math.max(0, pred - rmse) * 10) / 10,
        range_high: Math.round(Math.min(100, pred + rmse) * 10) / 10,
        predicted_category: categorize(pred),
        performance_category: categorize(fin),
      });
    }

    const n = students.length;
    const avgScore = +(students.reduce((a, s) => a + s.final_score, 0) / n).toFixed(1);
    const avgAtt = +(students.reduce((a, s) => a + s.attendance, 0) / n).toFixed(1);
    const passRate = +((students.filter((s) => s.final_score >= 50).length / n) * 100).toFixed(1);
    const category_counts: Record<string, number> = { Excellent: 0, Good: 0, Average: 0, "Needs Improvement": 0 };
    for (const s of students) category_counts[s.performance_category] += 1;

    return NextResponse.json({
      ...snapshot.overview,
      source_label: `Uploaded CSV (${file.name.slice(0, 80)})`,
      kpis: { total_students: n, avg_final_score: avgScore, avg_attendance: avgAtt, pass_rate: passRate },
      category_counts,
      students,
    });
  } catch {
    return NextResponse.json({ detail: "Failed to parse uploaded CSV." }, { status: 400 });
  }
}
