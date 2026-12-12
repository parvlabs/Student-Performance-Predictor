import { NextResponse } from "next/server";
import snapshot from "@/lib/cohort-snapshot.json";

export async function GET() {
  const students = snapshot.overview.students as Record<string, unknown>[];
  if (!students.length) {
    return new NextResponse("No student records available.\n", {
      status: 200,
      headers: { "Content-Type": "text/csv; charset=utf-8" },
    });
  }
  const headers = Object.keys(students[0]);
  const lines = [
    headers.join(","),
    ...students.map((row) =>
      headers
        .map((h) => {
          const val = String(row[h] ?? "");
          return /[",\n]/.test(val) ? `"${val.replace(/"/g, '""')}"` : val;
        })
        .join(",")
    ),
  ];

  return new NextResponse(lines.join("\n"), {
    status: 200,
    headers: {
      "Content-Type": "text/csv; charset=utf-8",
      "Content-Disposition": "attachment; filename=student_predictions.csv",
    },
  });
}
