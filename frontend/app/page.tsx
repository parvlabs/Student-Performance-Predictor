"use client";

import CorbelDashboard from "@/components/ui/corbel-sales-dashboard";

export default function HomePage() {
  return (
    <div className="min-h-screen w-full">
      <CorbelDashboard
        storeName="Student Performance Predictor"
        ownerName="Academic Analytics"
        palette="ocean"
        theme="light"
      />
    </div>
  );
}
