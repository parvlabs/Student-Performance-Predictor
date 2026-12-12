import { NextResponse } from "next/server";
import snapshot from "@/lib/cohort-snapshot.json";

export async function GET() {
  return NextResponse.json(snapshot.overview);
}
