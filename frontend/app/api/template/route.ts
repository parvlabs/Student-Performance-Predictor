import { NextResponse } from "next/server";

const SAMPLE_CSV = [
  "student_id,attendance,study_hours,assignment_avg,previous_score,final_score",
  "STU2001,88.0,4.5,82.0,79.0,84.0",
  "STU2002,72.5,2.5,68.0,65.0,69.5",
  "STU2003,94.0,6.0,91.0,89.0,93.0",
].join("\n");

export async function GET() {
  return new NextResponse(SAMPLE_CSV + "\n", {
    status: 200,
    headers: {
      "Content-Type": "text/csv; charset=utf-8",
      "Content-Disposition": "attachment; filename=student_template.csv",
    },
  });
}
