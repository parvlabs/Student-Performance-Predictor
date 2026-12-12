import { NextResponse } from "next/server";
import { readFile } from "node:fs/promises";
import path from "node:path";

export async function GET() {
  const pdfPath = path.join(process.cwd(), "public", "student_performance_report.pdf");
  const bytes = await readFile(pdfPath);
  return new NextResponse(bytes, {
    status: 200,
    headers: {
      "Content-Type": "application/pdf",
      "Content-Disposition": "attachment; filename=student_performance_report.pdf",
    },
  });
}
