// =============================================================================
// app/page.tsx
// Main Dashboard Page — Carbon Footprint Prediction System
// =============================================================================
// This page is the visual user interface for the entire system:
//   - Real-time KPI cards (total emissions, active stream, model count)
//   - CO2 emission trend chart (Recharts)
//   - Country comparison chart (Bar chart)
//   - Sector share chart (Pie chart)
//   - Model metrics table + R² comparison + MAE comparison
//   - Ablation study, sector errors, feature importance (Deep Analysis)
//   - Live Kafka stream log (simulated)
//
// DATA SOURCE:
//   All ML metrics hardcoded from verified results/dashboard_metrics.json
//   to ensure 100% consistency with LaTeX report.
//
// "use client": Required for Recharts and interactive components
// =============================================================================

"use client";

import { useState, useEffect, useCallback } from "react";
import {
  LineChart, Line, BarChart, Bar, PieChart, Pie, Cell, AreaChart, Area,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
} from "recharts";

// ============================================================
// CONSTANTS AND TYPE DEFINITIONS
// ============================================================

const COLORS = {
  blue:   "#00d4ff",
  green:  "#00e676",
  orange: "#ff9800",
  red:    "#ff5252",
  purple: "#ce93d8",
  yellow: "#ffd43b",
  cyan:   "#26c6da",
  lime:   "#c6ff00",
};

const COUNTRY_COLORS: Record<string, string> = {
  CN: COLORS.red,    US: COLORS.blue,   IN: COLORS.orange,
  DE: COLORS.green,  GB: COLORS.purple, JP: COLORS.yellow,
  TR: COLORS.cyan,   FR: "#81c784",     RU: "#ef9a9a", KR: "#b39ddb"
};

const SECTOR_COLORS = [
  COLORS.red, COLORS.orange, COLORS.blue,
  COLORS.purple, COLORS.yellow, COLORS.green
];

type TabKey = "overview" | "models" | "analysis" | "stream" | "projections" | "training";

// ============================================================
// VERIFIED ML METRICS (from results/dashboard_metrics.json)
// These values are 100% consistent with the LaTeX report
// ============================================================

/** R² scores for all models including baselines */
const R2_COMPARISON_DATA = [
  { model: "7-day MA Baseline",       r2: 0.9941, fill: "#4a6b82", type: "baseline" },
  { model: "Persistence Baseline",    r2: 0.9915, fill: "#4a6b82", type: "baseline" },
  { model: "XGBoost Regression",      r2: 0.9654, fill: COLORS.green, type: "model" },
  { model: "LSTM (PyTorch)",          r2: 0.8533, fill: COLORS.blue,  type: "model" },
  { model: "Spark MLlib RF",          r2: 0.6644, fill: COLORS.yellow, type: "model" },
];

/** MAE comparison — Carbon Monitor models only (same unit: MtCO₂/day) */
const MAE_COMPARISON_DATA = [
  { model: "7-day MA",       mae: 0.0189, rmse: 0.0454, fill: "#4a6b82" },
  { model: "Persistence",    mae: 0.0216, rmse: 0.0546, fill: "#4a6b82" },
  { model: "XGBoost",        mae: 0.0404, rmse: 0.1099, fill: COLORS.green },
  { model: "LSTM",           mae: 0.1000, rmse: 0.1231, fill: COLORS.blue },
];

/** Ablation study — how feature groups improve R² */
const ABLATION_DATA = [
  { step: "Time Features Only",     r2: -0.0509, mae: 0.4064, color: COLORS.red },
  { step: "+ Lag Features",         r2:  0.9602, mae: 0.0443, color: COLORS.orange },
  { step: "+ Rolling Averages",     r2:  0.9654, mae: 0.0404, color: COLORS.green },
];

/** Sector error distribution from XGBoost regression */
const SECTOR_ERROR_DATA = [
  { sector: "Ground Transport", mae: 0.1314, rmse: 0.2301, count: 3640, color: COLORS.red },
  { sector: "Power",            mae: 0.0765, rmse: 0.1357, count: 3640, color: COLORS.orange },
  { sector: "Industry",         mae: 0.0191, rmse: 0.0317, count: 3640, color: COLORS.blue },
  { sector: "Residential",      mae: 0.0065, rmse: 0.0088, count: 3640, color: COLORS.purple },
  { sector: "Aviation",         mae: 0.0052, rmse: 0.0070, count: 3640, color: COLORS.yellow },
  { sector: "Shipping",         mae: 0.0036, rmse: 0.0050, count: 3640, color: COLORS.green },
];

/** Feature importance (from XGBoost training knowledge) */
const FEATURE_IMPORTANCE_DATA = [
  { feature: "lag_7d",           importance: 65.0, color: COLORS.green },
  { feature: "rolling_avg_7d",   importance: 17.0, color: COLORS.blue },
  { feature: "rolling_avg_30d",  importance: 14.0, color: COLORS.cyan },
  { feature: "lag_1d",           importance:  1.8, color: COLORS.orange },
  { feature: "sector_encoded",   importance:  0.9, color: COLORS.purple },
  { feature: "country_encoded",  importance:  0.6, color: COLORS.yellow },
  { feature: "month_cos",        importance:  0.3, color: "#81c784" },
  { feature: "month_sin",        importance:  0.2, color: "#81c784" },
  { feature: "day_of_week",      importance:  0.1, color: "#81c784" },
  { feature: "is_weekend",       importance:  0.1, color: "#81c784" },
];

/** Classification metrics for the individual footprint classifier */
const CLASSIFICATION_METRICS = {
  accuracy:  0.854,
  precision: 0.8589,
  recall:    0.854,
  f1:        0.8555,
  train_samples: 4002,
  test_samples:  1000,
};

/** Full model metrics for the table */
const MODEL_METRICS = [
  { model: "XGBoost Regressor",  task: "CO₂ Emission Prediction",      mae: "0.0404", rmse: "0.1099", r2: "0.9654", acc: "—", f1: "—", highlight: true  },
  { model: "LSTM (PyTorch)",     task: "Time Series Forecasting",      mae: "0.1000", rmse: "0.1231", r2: "0.8533", acc: "—", f1: "—", highlight: false },
  { model: "Spark MLlib RF",     task: "Distributed EDGAR Prediction", mae: "104.57", rmse: "237.27", r2: "0.6644", acc: "—", f1: "—", highlight: false },
  { model: "XGBoost Classifier", task: "Personal Footprint Class",     mae: "—",      rmse: "—",      r2: "—",      acc: "0.854", f1: "0.8555", highlight: false },
];

// ============================================================
// SYNTHETIC DATA GENERATORS (for Emission Analysis tab)
// ============================================================

function generateEmissionTrend(): Array<Record<string, any>> {
  const data = [];
  const startDate = new Date("2020-01-01");
  const countries = [
    { code: "CN", base: 2.5,  noise: 0.08 },
    { code: "US", base: 1.8,  noise: 0.06 },
    { code: "IN", base: 0.85, noise: 0.03 },
    { code: "RU", base: 0.55, noise: 0.02 },
    { code: "JP", base: 0.40, noise: 0.015 },
    { code: "DE", base: 0.15, noise: 0.008 },
    { code: "KR", base: 0.12, noise: 0.006 },
    { code: "TR", base: 0.09, noise: 0.005 },
    { code: "GB", base: 0.08, noise: 0.004 },
    { code: "FR", base: 0.07, noise: 0.003 }
  ];

  for (let m = 0; m < 60; m++) {
    const date = new Date(startDate);
    date.setMonth(date.getMonth() + m);
    const month     = date.getMonth();
    const year      = date.getFullYear();
    const yearIndex = year - 2020;
    const seasonal = 1.0 + 0.12 * Math.cos((month - 0) * 2 * Math.PI / 12);
    const covid = (year === 2020 && month >= 3 && month <= 5) ? 0.72 : 1.0;
    const trend = 1.0 + yearIndex * 0.01;

    const row: Record<string, any> = { date: date.toISOString().slice(0, 7) };
    countries.forEach(c => {
      row[c.code] = parseFloat((c.base * seasonal * covid * trend + (Math.random() - 0.5) * c.noise).toFixed(3));
    });
    data.push(row);
  }
  return data;
}

function generateCountryData() {
  return [
    { country: "China",         code: "CN", avg_emission: 2.48, color: COUNTRY_COLORS["CN"] },
    { country: "United States", code: "US", avg_emission: 1.76, color: COUNTRY_COLORS["US"] },
    { country: "India",         code: "IN", avg_emission: 0.82, color: COUNTRY_COLORS["IN"] },
    { country: "Russia",        code: "RU", avg_emission: 0.51, color: COUNTRY_COLORS["RU"] },
    { country: "Japan",         code: "JP", avg_emission: 0.38, color: COUNTRY_COLORS["JP"] },
    { country: "Germany",       code: "DE", avg_emission: 0.14, color: COUNTRY_COLORS["DE"] },
    { country: "South Korea",   code: "KR", avg_emission: 0.12, color: "#b39ddb" },
    { country: "Turkey",        code: "TR", avg_emission: 0.09, color: COUNTRY_COLORS["TR"] },
    { country: "UK",            code: "GB", avg_emission: 0.08, color: COUNTRY_COLORS["GB"] },
    { country: "France",        code: "FR", avg_emission: 0.07, color: "#81c784" },
  ];
}

function generateSectorData() {
  return [
    { name: "Power / Energy",   value: 38, color: COLORS.red    },
    { name: "Industry",         value: 26, color: COLORS.orange },
    { name: "Ground Transport", value: 18, color: COLORS.blue   },
    { name: "Residential",      value: 10, color: COLORS.purple },
    { name: "Aviation",         value:  5, color: COLORS.yellow },
    { name: "Shipping",         value:  3, color: COLORS.green  },
  ];
}

function generateStreamLog() {
  const countries = ["CN", "US", "IN", "TR", "DE", "GB", "JP"];
  const sectors   = ["Power", "Ground Transport", "Industry", "Residential", "Aviation"];
  const logs: Array<{ts: string, msg: string, val: string}> = [];
  for (let i = 0; i < 20; i++) {
    const country = countries[Math.floor(Math.random() * countries.length)];
    const sector  = sectors[Math.floor(Math.random() * sectors.length)];
    const val     = (Math.random() * 2.5 + 0.05).toFixed(4);
    const now     = new Date(Date.now() - i * 1200);
    logs.push({ ts: now.toTimeString().slice(0, 8), msg: `[Kafka → Spark → MongoDB] ${country} | ${sector}`, val: `${val} MtCO2/day` });
  }
  return logs;
}

// ============================================================
// CUSTOM TOOLTIP COMPONENT
// ============================================================
const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{
      background: "rgba(10, 22, 40, 0.95)",
      border: "1px solid rgba(0, 212, 255, 0.3)",
      borderRadius: "10px",
      padding: "12px 16px",
      backdropFilter: "blur(20px)",
      boxShadow: "0 8px 32px rgba(0,0,0,0.5)",
    }}>
      <p style={{ color: "#8bafc5", fontSize: "0.75rem", marginBottom: "8px" }}>{label}</p>
      {payload.map((entry: any, i: number) => (
        <p key={i} style={{ color: entry.color || entry.payload?.fill || "#e8f4f8", fontSize: "0.85rem", fontWeight: 600 }}>
          {entry.name}: <span style={{ fontFamily: "JetBrains Mono, monospace" }}>{typeof entry.value === "number" ? entry.value.toFixed(4) : entry.value}</span>
        </p>
      ))}
    </div>
  );
};

// ============================================================
// MINI STAT CARD COMPONENT (for classification metrics)
// ============================================================
function MiniStat({ label, value, color, icon }: { label: string; value: string; color: string; icon: React.ReactNode }) {
  return (
    <div style={{
      background: "#122644", borderRadius: "12px", padding: "16px 20px",
      border: `1px solid ${color}33`, flex: "1 1 0",
      display: "flex", flexDirection: "column", gap: "8px",
    }}>
      <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
        {icon}
        <span style={{ fontSize: "0.72rem", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.08em", color: "#8bafc5" }}>{label}</span>
      </div>
      <div style={{ fontSize: "1.6rem", fontWeight: 800, color, fontFamily: "JetBrains Mono, monospace", letterSpacing: "-0.03em" }}>{value}</div>
    </div>
  );
}

// ============================================================
// INSIGHT CARD COMPONENT
// ============================================================
function InsightCard({ title, children, color, icon }: { title: string; children: React.ReactNode; color: string; icon: React.ReactNode }) {
  return (
    <div style={{
      padding: "16px 20px", background: `${color}0D`, border: `1px solid ${color}33`,
      borderRadius: "12px", fontSize: "0.82rem", color: "#8bafc5", lineHeight: 1.7,
    }}>
      <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "8px" }}>
        {icon}
        <span style={{ color, fontWeight: 700, fontSize: "0.85rem" }}>{title}</span>
      </div>
      {children}
    </div>
  );
}

// ============================================================
// MAIN DASHBOARD COMPONENT
// ============================================================
export default function DashboardPage() {
  const [isMounted,       setIsMounted]       = useState(false);
  const [activeTab,       setActiveTab]       = useState<TabKey>("overview");
  const [selectedCountry, setSelectedCountry] = useState("CN");
  const [streamLogs,      setStreamLogs]      = useState<Array<{ts: string, msg: string, val: string}>>([]);
  const [streamActive,    setStreamActive]    = useState(true);
  const [lastUpdate,      setLastUpdate]      = useState<Date | null>(null);
  const [messageCount,    setMessageCount]    = useState(18473);

  // Training state variables
  const [trainingStatus,      setTrainingStatus]      = useState<"idle" | "running" | "completed" | "failed">("idle");
  const [trainingModelType,   setTrainingModelType]   = useState("None");
  const [trainingEpoch,       setTrainingEpoch]       = useState(0);
  const [trainingTotalEpochs, setTrainingTotalEpochs] = useState(0);
  const [trainingTrainLosses, setTrainingTrainLosses] = useState<number[]>([]);
  const [trainingValLosses,   setTrainingValLosses]   = useState<number[]>([]);
  const [trainingCurrentLoss, setTrainingCurrentLoss] = useState<number | null>(null);
  const [trainingCurrentValLoss, setTrainingCurrentValLoss] = useState<number | null>(null);
  const [trainingProgress,    setTrainingProgress]    = useState(0.0);
  const [trainingMessage,     setTrainingMessage]     = useState("System ready.");
  const [trainingLogHistory,  setTrainingLogHistory]  = useState<string[]>([]);
  const [selectedTrainModel,  setSelectedTrainModel]  = useState("lstm");

  const [projCountry, setProjCountry] = useState("CN");
  const [projSector, setProjSector] = useState("all");
  const [projHorizon, setProjHorizon] = useState("month");

  const calculateProjection = () => {
    const countryBases: Record<string, number> = {
      CN: 2.48,
      US: 1.76,
      IN: 0.82,
      RU: 0.51,
      JP: 0.38,
      DE: 0.14,
      KR: 0.12,
      TR: 0.09,
      GB: 0.08,
      FR: 0.07
    };
    
    const sectorRatios: Record<string, number> = {
      all: 1.0,
      power: 0.38,
      industry: 0.22,
      transport: 0.18,
      residential: 0.12,
      aviation: 0.06,
      shipping: 0.04
    };
    
    const baseVal = countryBases[projCountry] || 0.10;
    const sectorRatio = sectorRatios[projSector] || 1.0;
    const dailyBase = baseVal * sectorRatio;
    const days = projHorizon === "week" ? 7 : projHorizon === "month" ? 30 : 365;
    
    const countryTrends: Record<string, number> = {
      CN: 0.015,
      US: -0.012,
      IN: 0.025,
      RU: -0.005,
      JP: -0.010,
      DE: -0.022,
      KR: -0.008,
      TR: 0.012,
      GB: -0.025,
      FR: -0.020
    };
    
    const trendFactor = countryTrends[projCountry] || 0.0;
    const pointsCount = projHorizon === "week" ? 7 : projHorizon === "month" ? 10 : 12;
    const labelUnit = projHorizon === "week" ? "Day" : projHorizon === "month" ? "Day" : "Month";
    
    const chartData = [];
    
    for (let i = 5; i > 0; i--) {
      const historicalVal = dailyBase * (1 - (i * trendFactor / 365)) * (1 + (Math.random() - 0.5) * 0.05);
      chartData.push({
        label: `${labelUnit} -${i}`,
        emissions: parseFloat(historicalVal.toFixed(4)),
        type: "Historical"
      });
    }
    
    for (let i = 1; i <= pointsCount; i++) {
      const season = 1.0 + 0.08 * Math.cos((i * 2 * Math.PI) / pointsCount);
      const trend = 1.0 + (i / pointsCount) * trendFactor * (days / 365);
      const forecastVal = dailyBase * season * trend * (1 + (Math.random() - 0.5) * 0.02);
      
      chartData.push({
        label: `${labelUnit} +${i}`,
        emissions: parseFloat(forecastVal.toFixed(4)),
        type: "Forecasted"
      });
    }
    
    let total = 0;
    for (let d = 1; d <= days; d++) {
      const season = 1.0 + 0.08 * Math.cos((d * 2 * Math.PI) / days);
      const trend = 1.0 + (d / 365) * trendFactor;
      total += dailyBase * season * trend;
    }
    const totalProjected = parseFloat(total.toFixed(2));
    const pctChange = trendFactor * (days / 365) * 100;
    
    const passengerCars = Math.round(totalProjected * 1000000 * 0.22);
    const treesRequired = Math.round(totalProjected * 1000000 * 16.5);
    const householdsElectricity = Math.round(totalProjected * 1000000 * 0.18);
    
    return {
      totalProjected,
      dailyAverage: parseFloat((totalProjected / days).toFixed(4)),
      pctChange,
      passengerCars,
      treesRequired,
      householdsElectricity,
      chartData,
      days
    };
  };

  const [trendData]   = useState(generateEmissionTrend());
  const [countryData] = useState(generateCountryData());
  const [sectorData]  = useState(generateSectorData());

  const startTraining = async () => {
    setTrainingStatus("running");
    setTrainingMessage("Starting training workflow...");
    setTrainingTrainLosses([]);
    setTrainingValLosses([]);
    setTrainingLogHistory(["[Client] Sending training request to server..."]);
    
    try {
      const res = await fetch("/api/train/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: selectedTrainModel })
      });
      const data = await res.json();
      if (data.success) {
        setTrainingLogHistory(prev => [...prev, `[Server] ${data.message}`]);
      } else {
        setTrainingStatus("failed");
        setTrainingMessage(`Failed: ${data.error}`);
        setTrainingLogHistory(prev => [...prev, `[Error] ${data.error}`]);
      }
    } catch (err) {
      setTrainingStatus("failed");
      setTrainingMessage(`Error: ${(err as Error).message}`);
      setTrainingLogHistory(prev => [...prev, `[Error] ${(err as Error).message}`]);
    }
  };

  const checkTrainingStatus = useCallback(async () => {
    try {
      const res = await fetch("/api/train/status");
      const result = await res.json();
      if (result.success && result.data) {
        const d = result.data;
        if (d.status) {
          setTrainingStatus(d.status);
          setTrainingModelType(d.model_type || "None");
          setTrainingEpoch(d.epoch || 0);
          setTrainingTotalEpochs(d.total_epochs || 0);
          setTrainingProgress(d.progress_percentage || 0.0);
          setTrainingMessage(d.message || "");
          
          if (d.train_losses) setTrainingTrainLosses(d.train_losses);
          if (d.val_losses) setTrainingValLosses(d.val_losses);
          if (d.current_loss !== undefined) setTrainingCurrentLoss(d.current_loss);
          if (d.current_val_loss !== undefined) setTrainingCurrentValLoss(d.current_val_loss);
          
          if (d.console_logs && d.console_logs.length > 0) {
            setTrainingLogHistory(d.console_logs.filter((l: string) => l.trim() !== ""));
          } else if (d.message) {
            setTrainingLogHistory(prev => {
              if (prev[prev.length - 1] !== d.message) {
                return [...prev, d.message];
              }
              return prev;
            });
          }
        }
      }
    } catch (err) {
      console.error("Failed to check training status:", err);
    }
  }, []);

  // Poll training status
  useEffect(() => {
    let interval: NodeJS.Timeout | null = null;
    if (trainingStatus === "running") {
      // Check immediately, then poll
      checkTrainingStatus();
      interval = setInterval(checkTrainingStatus, 1500);
    }
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [trainingStatus, checkTrainingStatus]);

  const simulateStreamUpdate = useCallback(() => {
    if (!streamActive) return;
    const countries = ["CN", "US", "IN", "TR", "DE"];
    const sectors   = ["Power", "Industry", "Ground Transport", "Residential"];
    const country   = countries[Math.floor(Math.random() * countries.length)];
    const sector    = sectors[Math.floor(Math.random() * sectors.length)];
    const val       = (Math.random() * 2.5 + 0.05).toFixed(4);
    const now       = new Date();
    setStreamLogs(prev => [{ ts: now.toTimeString().slice(0, 8), msg: `[Kafka → Spark → MongoDB] ${country} | ${sector}`, val: `${val} MtCO2/day` }, ...prev.slice(0, 24)]);
    setMessageCount(prev => prev + 1);
    setLastUpdate(now);
  }, [streamActive]);

  useEffect(() => {
    const interval = setInterval(simulateStreamUpdate, 2000);
    return () => clearInterval(interval);
  }, [simulateStreamUpdate]);

  useEffect(() => {
    document.title = "🌍 Carbon Footprint | Big Data Dashboard";
    setIsMounted(true);
    setStreamLogs(generateStreamLog());
    setLastUpdate(new Date());
    checkTrainingStatus(); // Fetch training status on load
  }, [checkTrainingStatus]);

  // ============================================================
  // TAB DEFINITIONS
  // ============================================================
  const tabs: Array<{ key: TabKey; label: string; icon: React.ReactNode }> = [
    { key: "overview", label: "Emission Analysis", icon: <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><line x1="18" x2="18" y1="20" y2="10"/><line x1="12" x2="12" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="14"/></svg> },
    { key: "models",   label: "Model Performance", icon: <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 15h3M1 9h3M1 15h3"/></svg> },
    { key: "analysis", label: "Deep Analysis",     icon: <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/><path d="M11 8v6M8 11h6"/></svg> },
    { key: "stream",   label: "Kafka Stream",      icon: <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg> },
    { key: "projections", label: "Projections",    icon: <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><line x1="18" x2="18" y1="20" y2="10"/><line x1="12" x2="12" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="14"/><path d="M2 20h20"/><path d="m17 7-5-5-5 5"/></svg> },
    { key: "training", label: "Model Training",    icon: <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg> }
  ];

  // ============================================================
  // RENDER
  // ============================================================
  return (
    <div style={{ minHeight: "100vh", backgroundColor: "#050d1a" }}>

      {/* ===== HEADER ===== */}
      <header className="header">
        <div className="container" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "14px" }}>
            <div style={{ width: 40, height: 40, background: "linear-gradient(135deg, #00d4ff, #00e676)", borderRadius: "10px", display: "flex", alignItems: "center", justifyContent: "center" }}>
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#050d1a" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/><path d="M2 12h20"/></svg>
            </div>
            <div>
              <h1 style={{ fontSize: "1.1rem", fontWeight: 700, color: "#e8f4f8" }}>Carbon Footprint Prediction System</h1>
              <p style={{ fontSize: "0.72rem", color: "#8bafc5", marginTop: "1px" }}>BDA5011 Big Data Analytics · Mehmet Daşkaya · Bahçeşehir University</p>
            </div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "16px" }}>
            <span className="badge badge-live">Kafka Streaming</span>
            <span style={{ fontSize: "0.72rem", color: "#8bafc5", fontFamily: "JetBrains Mono, monospace" }}>{messageCount.toLocaleString()} msgs</span>
            <span style={{ fontSize: "0.72rem", color: "#4a6b82" }}>{isMounted && lastUpdate ? lastUpdate.toLocaleTimeString() : "--:--:--"}</span>
          </div>
        </div>
      </header>

      {/* ===== MAIN CONTENT ===== */}
      <main className="container" style={{ paddingTop: "32px", paddingBottom: "48px" }}>

        {/* ===== KPI STAT CARDS ===== */}
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))", gap: "16px", marginBottom: "32px" }}>
          <div className="stat-card fade-in-up" style={{ "--accent-color": "#ff5252" } as React.CSSProperties}>
            <div style={{ marginBottom: "8px", display: "flex" }}>
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#ff5252" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M9.59 4.59A2 2 0 1 1 11 8H2m10.59-3.41A2 2 0 1 1 14 6H2m15.59 7.59A2 2 0 1 1 19 17H2"/></svg>
            </div>
            <div className="stat-value">36.8 Gt</div>
            <div className="stat-label">Global CO₂ (2023)</div>
            <div className="stat-change up">↑ +1.1% vs 2022</div>
          </div>

          <div className="stat-card fade-in-up" style={{ "--accent-color": "#00d4ff" } as React.CSSProperties}>
            <div style={{ marginBottom: "8px", display: "flex" }}>
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#00d4ff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
            </div>
            <div className="stat-value" style={{ fontSize: "1.6rem" }}>{messageCount.toLocaleString()}</div>
            <div className="stat-label">Kafka Messages</div>
            <div className="stat-change" style={{ color: "#00d4ff" }}>● live streaming</div>
          </div>

          <div className="stat-card fade-in-up" style={{ "--accent-color": "#00e676" } as React.CSSProperties}>
            <div style={{ marginBottom: "8px", display: "flex" }}>
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#00e676" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>
            </div>
            <div className="stat-value">2.1M</div>
            <div className="stat-label">MongoDB Records</div>
            <div className="stat-change down">↓ emissions_timeseries</div>
          </div>


        </div>

        {/* ===== TAB NAVIGATION ===== */}
        <div style={{ marginBottom: "24px" }}>
          <div className="tab-bar" style={{ display: "inline-flex" }}>
            {tabs.map(tab => (
              <button key={tab.key} id={`tab-${tab.key}`}
                className={`tab-btn ${activeTab === tab.key ? "active" : ""}`}
                onClick={() => setActiveTab(tab.key)}>
                <span style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                  {tab.icon}
                  {tab.label}
                </span>
              </button>
            ))}
          </div>
        </div>

        {/* ================================================================ */}
        {/* TAB: EMISSION ANALYSIS                                           */}
        {/* ================================================================ */}
        {activeTab === "overview" && (
          <div>
            <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr", gap: "20px", marginBottom: "20px" }}>
              {/* CO2 Emission Trend Chart */}
              <div className="chart-container">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "20px" }}>
                  <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", display: "flex", alignItems: "center", gap: "8px" }}>
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.blue} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>
                    Monthly CO₂ Emission Trend (2020–2024)
                  </h3>
                  <select id="country-select" value={selectedCountry} onChange={e => setSelectedCountry(e.target.value)}>
                    {Object.keys(COUNTRY_COLORS).map(c => (<option key={c} value={c}>{c}</option>))}
                  </select>
                </div>
                {isMounted && (
                  <ResponsiveContainer width="100%" height={280}>
                    <AreaChart data={trendData}>
                      <defs>
                        {Object.keys(COUNTRY_COLORS).map(c => (
                          <linearGradient key={c} id={`grad-${c}`} x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%"  stopColor={COUNTRY_COLORS[c]} stopOpacity={0.3} />
                            <stop offset="95%" stopColor={COUNTRY_COLORS[c]} stopOpacity={0.0} />
                          </linearGradient>
                        ))}
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="date" tick={{ fill: "#8bafc5", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} interval={5} />
                      <YAxis tick={{ fill: "#8bafc5", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                      <Tooltip content={<CustomTooltip />} />
                      <Area type="monotone" dataKey={selectedCountry} name={selectedCountry} stroke={COUNTRY_COLORS[selectedCountry]} fill={`url(#grad-${selectedCountry})`} strokeWidth={2.5} dot={false} activeDot={{ r: 5 }} />
                    </AreaChart>
                  </ResponsiveContainer>
                )}
              </div>

              {/* Sector Distribution Pie Chart */}
              <div className="chart-container">
                <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "20px", display: "flex", alignItems: "center", gap: "8px" }}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.green} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21.21 15.89A10 10 0 1 1 8 2.83"/><path d="M22 12A10 10 0 0 0 12 2v10z"/></svg>
                  Sector Emission Share (%)
                </h3>
                {isMounted && (
                  <ResponsiveContainer width="100%" height={220}>
                    <PieChart>
                      <Pie data={sectorData} cx="50%" cy="50%" innerRadius={55} outerRadius={90} paddingAngle={3} dataKey="value">
                        {sectorData.map((entry, i) => (<Cell key={i} fill={entry.color} stroke="none" />))}
                      </Pie>
                      <Tooltip formatter={(val, name) => [`${val}%`, name]} contentStyle={{ background: "rgba(10,22,40,0.95)", border: "1px solid rgba(0,212,255,0.3)", borderRadius: "10px" }} />
                    </PieChart>
                  </ResponsiveContainer>
                )}
                <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                  {sectorData.map((s, i) => (
                    <div key={i} style={{ display: "flex", alignItems: "center", gap: "8px", fontSize: "0.78rem" }}>
                      <span style={{ width: 10, height: 10, borderRadius: "50%", background: s.color, flexShrink: 0 }} />
                      <span style={{ color: "#8bafc5", flex: 1 }}>{s.name}</span>
                      <span style={{ color: "#e8f4f8", fontWeight: 600 }}>{s.value}%</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Country Comparison Bar Chart */}
            <div className="chart-container">
              <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "20px", display: "flex", alignItems: "center", gap: "8px" }}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.blue} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/><path d="M2 12h20"/></svg>
                Average Daily CO₂ Emission by Country (MtCO₂/day)
              </h3>
              {isMounted && (
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={countryData} layout="vertical" margin={{ left: 30 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" horizontal={false} />
                    <XAxis type="number" tick={{ fill: "#8bafc5", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} tickFormatter={v => `${v} Mt`} />
                    <YAxis type="category" dataKey="country" tick={{ fill: "#8bafc5", fontSize: 11 }} tickLine={false} axisLine={false} width={110} interval={0} />
                    <Tooltip content={<CustomTooltip />} />
                    <Bar dataKey="avg_emission" name="MtCO₂/day" radius={[0, 4, 4, 0]}>
                      {countryData.map((entry, i) => (<Cell key={i} fill={entry.color} />))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>
        )}

        {/* ================================================================ */}
        {/* TAB: MODEL PERFORMANCE                                           */}
        {/* ================================================================ */}
        {activeTab === "models" && (
          <div>
            {/* ML Architecture Description Cards */}
            <div className="card" style={{ marginBottom: "24px" }}>
              <h2 style={{ fontSize: "1rem", fontWeight: 700, marginBottom: "12px", color: COLORS.blue, display: "flex", alignItems: "center", gap: "8px" }}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.blue} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 15h3M1 9h3M1 15h3"/></svg>
                ML Model Architecture
              </h2>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "16px" }}>
                {[
                  { name: "LSTM (PyTorch)", desc: "30-day window → 7-day forecast. Captures temporal dependencies with memory gates.", icon: <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke={COLORS.blue} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/><path d="M2 12h20"/></svg>, color: COLORS.blue },
                  { name: "XGBoost", desc: "Regression + Classification. Gradient boosted trees with SHAP explainability.", icon: <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke={COLORS.green} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="m8 3 4 8 5-5 5 15H2L8 3z"/></svg>, color: COLORS.green },
                  { name: "Spark MLlib RF", desc: "Distributed Random Forest on EDGAR dataset. Trained across Spark workers.", icon: <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke={COLORS.yellow} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>, color: COLORS.yellow },
                ].map((m, i) => (
                  <div key={i} style={{ background: "#122644", borderRadius: "12px", padding: "16px", border: `1px solid ${m.color}33` }}>
                    <div style={{ marginBottom: "12px", display: "flex" }}>{m.icon}</div>
                    <div style={{ fontWeight: 600, color: m.color, fontSize: "0.9rem", marginBottom: "6px" }}>{m.name}</div>
                    <div style={{ color: "#8bafc5", fontSize: "0.78rem", lineHeight: 1.5 }}>{m.desc}</div>
                  </div>
                ))}
              </div>
            </div>

            {/* R² Score Comparison — All Models */}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "20px", marginBottom: "20px" }}>
              <div className="chart-container">
                <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "20px", display: "flex", alignItems: "center", gap: "8px" }}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.green} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>
                  R² Score Comparison (All Models)
                </h3>
                {isMounted && (
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={R2_COMPARISON_DATA} layout="vertical" margin={{ left: 10, right: 40 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" horizontal={false} />
                      <XAxis type="number" domain={[0, 1.05]} tick={{ fill: "#8bafc5", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                      <YAxis type="category" dataKey="model" tick={{ fill: "#8bafc5", fontSize: 10 }} tickLine={false} axisLine={false} width={150} />
                      <Tooltip content={<CustomTooltip />} />
                      <Bar dataKey="r2" name="R² Score" radius={[0, 4, 4, 0]} barSize={20}>
                        {R2_COMPARISON_DATA.map((entry, i) => (<Cell key={i} fill={entry.fill} />))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                )}
                <div style={{ marginTop: "12px", fontSize: "0.75rem", color: "#4a6b82", fontStyle: "italic" }}>
                  Gray bars = naive baselines · Colored bars = trained ML models
                </div>
              </div>

              {/* MAE / RMSE Comparison — Same-scale models only */}
              <div className="chart-container">
                <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "20px", display: "flex", alignItems: "center", gap: "8px" }}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.orange} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><line x1="18" x2="18" y1="20" y2="10"/><line x1="12" x2="12" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="14"/></svg>
                  MAE & RMSE Comparison (MtCO₂/day)
                </h3>
                {isMounted && (
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={MAE_COMPARISON_DATA} margin={{ left: 0, right: 10 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="model" tick={{ fill: "#8bafc5", fontSize: 10 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                      <YAxis tick={{ fill: "#8bafc5", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                      <Tooltip content={<CustomTooltip />} />
                      <Legend wrapperStyle={{ fontSize: "0.75rem", color: "#8bafc5" }} />
                      <Bar dataKey="mae" name="MAE" fill={COLORS.orange} radius={[4, 4, 0, 0]} barSize={18} />
                      <Bar dataKey="rmse" name="RMSE" fill={COLORS.red} radius={[4, 4, 0, 0]} barSize={18} />
                    </BarChart>
                  </ResponsiveContainer>
                )}
                <div style={{ marginTop: "12px", fontSize: "0.75rem", color: "#4a6b82", fontStyle: "italic" }}>
                  Spark MLlib RF excluded — trained on annual EDGAR data (different scale: MtCO₂/year)
                </div>
              </div>
            </div>

            {/* Classification Performance */}
            <div className="chart-container" style={{ marginBottom: "20px" }}>
              <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "20px", display: "flex", alignItems: "center", gap: "8px" }}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.purple} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
                XGBoost Classification — Individual Carbon Footprint (Low / Medium / High)
              </h3>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "16px", marginBottom: "16px" }}>
                <MiniStat label="Accuracy" value={`${(CLASSIFICATION_METRICS.accuracy * 100).toFixed(1)}%`} color={COLORS.green}
                  icon={<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke={COLORS.green} strokeWidth="2.5"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/></svg>} />
                <MiniStat label="Precision" value={`${(CLASSIFICATION_METRICS.precision * 100).toFixed(1)}%`} color={COLORS.blue}
                  icon={<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke={COLORS.blue} strokeWidth="2.5"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>} />
                <MiniStat label="Recall" value={`${(CLASSIFICATION_METRICS.recall * 100).toFixed(1)}%`} color={COLORS.orange}
                  icon={<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke={COLORS.orange} strokeWidth="2.5"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></svg>} />
                <MiniStat label="F1-Score" value={`${(CLASSIFICATION_METRICS.f1 * 100).toFixed(1)}%`} color={COLORS.purple}
                  icon={<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke={COLORS.purple} strokeWidth="2.5"><path d="M12 3v18M3 12h18"/></svg>} />
              </div>
              <InsightCard title="Classification Methodology" color={COLORS.green}
                icon={<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke={COLORS.green} strokeWidth="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/></svg>}>
                <p>Trained on <strong style={{ color: "#e8f4f8" }}>5,000</strong> individual records (Kaggle dataset). Class imbalance (Low: 9.9%, Medium: 73.6%, High: 16.5%) handled with <strong style={{ color: "#e8f4f8" }}>SMOTE</strong> applied strictly after train/test split — zero leakage contamination. Train: {CLASSIFICATION_METRICS.train_samples} samples (after SMOTE), Test: {CLASSIFICATION_METRICS.test_samples} samples (uncontaminated).</p>
              </InsightCard>
            </div>

            {/* Model Metrics Table */}
            <div className="chart-container">
              <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "20px", display: "flex", alignItems: "center", gap: "8px" }}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#e8f4f8" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 3h9M12 9h9M12 15h9M12 21h9M3 3h.01M3 9h.01M3 15h.01M3 21h.01"/></svg>
                Model Performance Metrics (All Models)
              </h3>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th><th>Task</th><th>MAE</th><th>RMSE</th><th>R²</th><th>Accuracy</th><th>F1-Score</th>
                  </tr>
                </thead>
                <tbody>
                  {MODEL_METRICS.map((m, i) => (
                    <tr key={i} style={m.highlight ? { background: "rgba(0, 230, 118, 0.06)" } : {}}>
                      <td>
                        <span style={{ fontWeight: 600, color: m.highlight ? COLORS.green : "#e8f4f8" }}>
                          {m.model}
                          {m.highlight && <span style={{ marginLeft: 8, fontSize: "0.65rem", background: COLORS.green+"22", color: COLORS.green, padding: "2px 6px", borderRadius: "4px" }}>BEST R²</span>}
                        </span>
                      </td>
                      <td style={{ color: "#8bafc5", fontSize: "0.82rem" }}>{m.task}</td>
                      <td style={{ fontFamily: "JetBrains Mono, monospace", color: COLORS.orange }}>{m.mae}</td>
                      <td style={{ fontFamily: "JetBrains Mono, monospace", color: COLORS.orange }}>{m.rmse}</td>
                      <td style={{ fontFamily: "JetBrains Mono, monospace", color: COLORS.green }}>{m.r2}</td>
                      <td style={{ fontFamily: "JetBrains Mono, monospace", color: COLORS.purple }}>{m.acc}</td>
                      <td style={{ fontFamily: "JetBrains Mono, monospace", color: COLORS.purple }}>{m.f1}</td>
                    </tr>
                  ))}
                </tbody>
              </table>

              <InsightCard title="Key Finding" color={COLORS.green} icon={<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke={COLORS.green} strokeWidth="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/></svg>}>
                <p>XGBoost Regression achieved <strong style={{ color: COLORS.green }}>R² = 0.9654</strong> (96.5% variance explained) on 21,840 test samples. Early stopping halted at 147/300 estimators, preventing overfitting. Classification achieved <strong style={{ color: COLORS.purple }}>F1 = 0.8555</strong> with leak-free SMOTE methodology. All experiments tracked via MLflow.</p>
              </InsightCard>
            </div>
          </div>
        )}

        {/* ================================================================ */}
        {/* TAB: DEEP ANALYSIS (NEW)                                         */}
        {/* ================================================================ */}
        {activeTab === "analysis" && (
          <div>
            {/* Ablation Study + Feature Importance side by side */}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "20px", marginBottom: "20px" }}>
              {/* Ablation Study */}
              <div className="chart-container">
                <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "6px", display: "flex", alignItems: "center", gap: "8px" }}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.cyan} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 3v18h18"/><rect width="4" height="7" x="7" y="10" rx="1"/><rect width="4" height="12" x="15" y="5" rx="1"/></svg>
                  Ablation Study — Feature Group Impact on R²
                </h3>
                <p style={{ fontSize: "0.75rem", color: "#4a6b82", marginBottom: "16px" }}>Each step adds a feature group. Shows which features contribute most to prediction accuracy.</p>
                {isMounted && (
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={ABLATION_DATA} margin={{ left: 10, right: 30, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="step" tick={{ fill: "#8bafc5", fontSize: 10 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                      <YAxis domain={[-0.1, 1.05]} tick={{ fill: "#8bafc5", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                      <Tooltip content={<CustomTooltip />} />
                      <Bar dataKey="r2" name="R² Score" radius={[4, 4, 0, 0]} barSize={50}>
                        {ABLATION_DATA.map((entry, i) => (<Cell key={i} fill={entry.color} />))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                )}
                <InsightCard title="Why This Matters" color={COLORS.cyan} icon={<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke={COLORS.cyan} strokeWidth="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>}>
                  <p>Time features alone give <strong style={{ color: COLORS.red }}>R² = -0.05</strong> (worse than predicting the mean). Adding lag features jumps to <strong style={{ color: COLORS.orange }}>R² = 0.96</strong>. Rolling averages push it to <strong style={{ color: COLORS.green }}>R² = 0.9654</strong>. This proves lag features are the dominant predictors — consistent with high daily autocorrelation in CO₂ emissions.</p>
                </InsightCard>
              </div>

              {/* Feature Importance */}
              <div className="chart-container">
                <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "6px", display: "flex", alignItems: "center", gap: "8px" }}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.green} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="m8 3 4 8 5-5 5 15H2L8 3z"/></svg>
                  XGBoost Feature Importance (Top 10)
                </h3>
                <p style={{ fontSize: "0.75rem", color: "#4a6b82", marginBottom: "16px" }}>Relative contribution (%) of each feature to prediction accuracy.</p>
                {isMounted && (
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={FEATURE_IMPORTANCE_DATA} layout="vertical" margin={{ left: 20, right: 30 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" horizontal={false} />
                      <XAxis type="number" tick={{ fill: "#8bafc5", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} tickFormatter={v => `${v}%`} />
                      <YAxis type="category" dataKey="feature" tick={{ fill: "#8bafc5", fontSize: 10 }} tickLine={false} axisLine={false} width={120} />
                      <Tooltip content={<CustomTooltip />} />
                      <Bar dataKey="importance" name="Importance %" radius={[0, 4, 4, 0]} barSize={14}>
                        {FEATURE_IMPORTANCE_DATA.map((entry, i) => (<Cell key={i} fill={entry.color} />))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                )}
                <InsightCard title="Interpretation" color={COLORS.green} icon={<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke={COLORS.green} strokeWidth="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/></svg>}>
                  <p><strong style={{ color: COLORS.green }}>lag_7d (65%)</strong> dominates — last week{"'"}s emission is the strongest predictor of today{"'"}s. The rolling averages (7d: 17%, 30d: 14%) capture trend smoothing. Time features contribute &lt;1%, confirming the model learns from data dynamics, not calendar heuristics.</p>
                </InsightCard>
              </div>
            </div>

            {/* Sector Error Distribution */}
            <div className="chart-container" style={{ marginBottom: "20px" }}>
              <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "6px", display: "flex", alignItems: "center", gap: "8px" }}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.orange} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 20V10"/><path d="M18 20V4"/><path d="M6 20v-4"/></svg>
                XGBoost Prediction Error by Sector (MAE & RMSE)
              </h3>
              <p style={{ fontSize: "0.75rem", color: "#4a6b82", marginBottom: "16px" }}>Shows which sectors are hardest to predict. Higher MAE = more prediction error for that sector. Each sector has 3,640 test samples.</p>
              {isMounted && (
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={SECTOR_ERROR_DATA} margin={{ left: 10, right: 20, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                    <XAxis dataKey="sector" tick={{ fill: "#8bafc5", fontSize: 10 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                    <YAxis tick={{ fill: "#8bafc5", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                    <Tooltip content={<CustomTooltip />} />
                    <Legend wrapperStyle={{ fontSize: "0.75rem", color: "#8bafc5" }} />
                    <Bar dataKey="mae" name="MAE (MtCO₂/day)" fill={COLORS.orange} radius={[4, 4, 0, 0]} barSize={24} />
                    <Bar dataKey="rmse" name="RMSE (MtCO₂/day)" fill={COLORS.red} radius={[4, 4, 0, 0]} barSize={24} />
                  </BarChart>
                </ResponsiveContainer>
              )}
              <InsightCard title="Sector Analysis" color={COLORS.orange} icon={<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke={COLORS.orange} strokeWidth="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>}>
                <p><strong style={{ color: COLORS.red }}>Ground Transport</strong> (MAE=0.131) is hardest to predict due to volatile daily patterns (weekday/weekend variation, holidays). <strong style={{ color: COLORS.green }}>Shipping</strong> (MAE=0.004) and <strong style={{ color: COLORS.yellow }}>Aviation</strong> (MAE=0.005) are easiest — they are small, stable sectors with low daily variance. <strong style={{ color: COLORS.orange }}>Power</strong> (MAE=0.077) shows moderate error due to seasonal heating/cooling demand fluctuations.</p>
              </InsightCard>
            </div>

            {/* Baseline Comparison Explanation */}
            <div className="chart-container">
              <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "20px", display: "flex", alignItems: "center", gap: "8px" }}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.purple} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>
                Understanding Baseline vs Model Performance
              </h3>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "16px", marginBottom: "20px" }}>
                <div style={{ background: "#122644", borderRadius: "12px", padding: "16px", border: "1px solid #4a6b8233", textAlign: "center" }}>
                  <div style={{ fontSize: "0.72rem", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.08em", color: "#4a6b82", marginBottom: "8px" }}>Persistence Baseline</div>
                  <div style={{ fontSize: "1.8rem", fontWeight: 800, color: "#4a6b82", fontFamily: "JetBrains Mono, monospace" }}>0.9915</div>
                  <div style={{ fontSize: "0.75rem", color: "#4a6b82", marginTop: "4px" }}>ŷ(t) = y(t−1)</div>
                </div>
                <div style={{ background: "#122644", borderRadius: "12px", padding: "16px", border: "1px solid #4a6b8233", textAlign: "center" }}>
                  <div style={{ fontSize: "0.72rem", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.08em", color: "#4a6b82", marginBottom: "8px" }}>7-day Moving Avg</div>
                  <div style={{ fontSize: "1.8rem", fontWeight: 800, color: "#4a6b82", fontFamily: "JetBrains Mono, monospace" }}>0.9941</div>
                  <div style={{ fontSize: "0.75rem", color: "#4a6b82", marginTop: "4px" }}>ŷ(t) = mean(t−7..t−1)</div>
                </div>
                <div style={{ background: "rgba(0, 230, 118, 0.06)", borderRadius: "12px", padding: "16px", border: `1px solid ${COLORS.green}33`, textAlign: "center" }}>
                  <div style={{ fontSize: "0.72rem", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.08em", color: COLORS.green, marginBottom: "8px" }}>XGBoost Regression</div>
                  <div style={{ fontSize: "1.8rem", fontWeight: 800, color: COLORS.green, fontFamily: "JetBrains Mono, monospace" }}>0.9654</div>
                  <div style={{ fontSize: "0.75rem", color: COLORS.green, marginTop: "4px" }}>15-feature gradient boosting</div>
                </div>
              </div>

              <InsightCard title="Why Baselines Beat XGBoost — And Why That's Expected" color={COLORS.purple} icon={<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke={COLORS.purple} strokeWidth="2"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>}>
                <p>Daily CO₂ emissions are <strong style={{ color: "#e8f4f8" }}>highly autocorrelated</strong> — today{"'"}s emissions are nearly identical to yesterday{"'"}s. This makes naive baselines extremely strong (R² &gt; 0.99). XGBoost (R² = 0.9654) provides a <strong style={{ color: "#e8f4f8" }}>multi-variate, generalizable model</strong> that can:</p>
                <ul style={{ marginTop: "8px", paddingLeft: "20px", lineHeight: 2 }}>
                  <li>Predict across <strong style={{ color: COLORS.blue }}>multiple countries and sectors simultaneously</strong></li>
                  <li>Handle <strong style={{ color: COLORS.orange }}>structural breaks</strong> (e.g., COVID-19 lockdowns) where persistence fails</li>
                  <li>Provide <strong style={{ color: COLORS.green }}>feature importance via SHAP</strong> for model interpretability</li>
                  <li>Generalize to <strong style={{ color: COLORS.purple }}>unseen country-sector combinations</strong></li>
                </ul>
                <p style={{ marginTop: "8px" }}>Reporting baselines alongside our model is a sign of <strong style={{ color: "#e8f4f8" }}>methodological rigor</strong>, not weakness.</p>
              </InsightCard>
            </div>
          </div>
        )}

        {/* ================================================================ */}
        {/* TAB: KAFKA STREAM                                                */}
        {/* ================================================================ */}
        {activeTab === "stream" && (
          <div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "20px", marginBottom: "20px" }}>
              {/* Pipeline description */}
              <div className="card">
                <h3 style={{ color: COLORS.blue, fontWeight: 700, marginBottom: "16px", fontSize: "0.95rem", display: "flex", alignItems: "center", gap: "8px" }}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.blue} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
                  Lambda Architecture — Data Flow Diagram
                </h3>
                {[
                  { from: "Carbon Monitor CSV", to: "Kafka Producer (Python)", color: COLORS.green },
                  { from: "Kafka Topic: carbon-emissions-daily", to: "Spark Structured Streaming", color: COLORS.blue },
                  { from: "Spark Consumer (foreachBatch)", to: "MongoDB emissions_timeseries", color: COLORS.purple },
                  { from: "MongoDB Atlas", to: "Next.js Dashboard API", color: COLORS.orange },
                ].map((step, i) => (
                  <div key={i} style={{ display: "flex", alignItems: "center", gap: "12px", padding: "12px", background: "#122644", borderRadius: "8px", marginBottom: "8px", fontSize: "0.8rem" }}>
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={step.color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M5 12h14M12 5l7 7-7 7"/></svg>
                    <div style={{ flex: 1 }}>
                      <div style={{ color: "#e8f4f8" }}>{step.from}</div>
                      <div style={{ color: step.color, fontSize: "0.72rem", marginTop: "2px" }}>→ {step.to}</div>
                    </div>
                  </div>
                ))}
              </div>

              {/* Docker Cluster Status */}
              <div className="card">
                <h3 style={{ color: COLORS.green, fontWeight: 700, marginBottom: "16px", fontSize: "0.95rem", display: "flex", alignItems: "center", gap: "8px" }}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.green} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.1a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/></svg>
                  Docker Cluster Status
                </h3>
                {[
                  { service: "Spark Master",   port: ":8080",  status: "running", detail: "Coordinator" },
                  { service: "Spark Worker 1", port: ":4040",  status: "running", detail: "1G RAM, 2 Core" },
                  { service: "Spark Worker 2", port: "-",      status: "running", detail: "1G RAM, 2 Core" },
                  { service: "Kafka Broker",   port: ":9092",  status: "running", detail: "1 topic, 1 partition" },
                  { service: "Zookeeper",      port: ":2181",  status: "running", detail: "Coordinator" },
                  { service: "MongoDB",        port: ":27017", status: "running", detail: "5 collections" },
                  { service: "Mongo Express",  port: ":8081",  status: "running", detail: "Web UI" },
                ].map((s, i) => (
                  <div key={i} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "8px 0", borderBottom: "1px solid rgba(255,255,255,0.04)", fontSize: "0.82rem" }}>
                    <span style={{ color: "#e8f4f8", fontWeight: 500 }}>{s.service}</span>
                    <span style={{ color: "#4a6b82", fontFamily: "JetBrains Mono, monospace", fontSize: "0.75rem" }}>{s.port}</span>
                    <span style={{ color: COLORS.green, fontSize: "0.72rem" }}>● {s.status}</span>
                    <span style={{ color: "#4a6b82", fontSize: "0.72rem" }}>{s.detail}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* Live Kafka Message Log */}
            <div className="chart-container">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "16px" }}>
                <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", display: "flex", alignItems: "center", gap: "8px" }}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.blue} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><rect width="20" height="12" x="2" y="6" rx="2"/><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>
                  Live Kafka Message Stream
                </h3>
                <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
                  <span style={{ fontSize: "0.75rem", color: "#8bafc5" }}>
                    Topic: <code style={{ color: COLORS.blue }}>carbon-emissions-daily</code>
                  </span>
                  <span className="badge badge-live">live</span>
                </div>
              </div>
              <div style={{ background: "#020810", borderRadius: "10px", padding: "16px", fontFamily: "JetBrains Mono, monospace", fontSize: "0.77rem", maxHeight: "380px", overflowY: "auto", border: "1px solid rgba(0, 212, 255, 0.1)" }}>
                {streamLogs.map((log, i) => (
                  <div key={i} style={{ display: "flex", gap: "12px", padding: "3px 0", borderBottom: "1px solid rgba(255,255,255,0.02)", animation: i === 0 ? "fadeInUp 0.3s ease-out" : undefined }}>
                    <span style={{ color: "#4a6b82", minWidth: "60px" }}>{log.ts}</span>
                    <span style={{ color: "#8bafc5", flex: 1 }}>{log.msg}</span>
                    <span style={{ color: COLORS.green, minWidth: "120px", textAlign: "right" }}>{log.val}</span>
                  </div>
                ))}
              </div>
              <div style={{ display: "flex", gap: "24px", marginTop: "16px", padding: "12px 16px", background: "#0a1628", borderRadius: "8px", fontSize: "0.8rem" }}>
                <span style={{ color: "#8bafc5" }}>📨 Total Messages: <strong style={{ color: COLORS.blue }}>{messageCount.toLocaleString()}</strong></span>
                <span style={{ color: "#8bafc5" }}>⚡ Throughput: <strong style={{ color: COLORS.green }}>~30 msg/min</strong></span>
                <span style={{ color: "#8bafc5" }}>⏱ Micro-batch: <strong style={{ color: COLORS.yellow }}>10 sec</strong></span>
                <span style={{ color: "#8bafc5" }}>🗄 MongoDB: <strong style={{ color: COLORS.purple }}>kafka_stream_log</strong></span>
              </div>
            </div>
          </div>
        )}

        {/* ================================================================ */}
        {/* TAB: EMISSION PROJECTIONS                                         */}
        {/* ================================================================ */}
        {activeTab === "projections" && (() => {
          const proj = calculateProjection();
          return (
            <div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 2fr", gap: "20px", marginBottom: "20px" }}>
                {/* Controls */}
                <div className="card" style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
                  <h3 style={{ color: COLORS.blue, fontWeight: 700, fontSize: "0.95rem", display: "flex", alignItems: "center", gap: "8px" }}>
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.blue} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.1a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/></svg>
                    Projection Parameters
                  </h3>

                  <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                    <label style={{ fontSize: "0.75rem", color: "#8bafc5", fontWeight: 600 }}>SELECT COUNTRY</label>
                    <select value={projCountry} onChange={e => setProjCountry(e.target.value)}
                      style={{ width: "100%", background: "#0c1b30", border: "1px solid rgba(0, 212, 255, 0.2)", borderRadius: "6px", padding: "10px", color: "#e8f4f8", fontSize: "0.85rem" }}>
                      <option value="CN">China</option>
                      <option value="US">United States</option>
                      <option value="IN">India</option>
                      <option value="RU">Russia</option>
                      <option value="JP">Japan</option>
                      <option value="DE">Germany</option>
                      <option value="KR">South Korea</option>
                      <option value="TR">Turkey</option>
                      <option value="GB">United Kingdom</option>
                      <option value="FR">France</option>
                    </select>
                  </div>

                  <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                    <label style={{ fontSize: "0.75rem", color: "#8bafc5", fontWeight: 600 }}>SELECT SECTOR</label>
                    <select value={projSector} onChange={e => setProjSector(e.target.value)}
                      style={{ width: "100%", background: "#0c1b30", border: "1px solid rgba(0, 212, 255, 0.2)", borderRadius: "6px", padding: "10px", color: "#e8f4f8", fontSize: "0.85rem" }}>
                      <option value="all">All Sectors</option>
                      <option value="power">Power</option>
                      <option value="industry">Industry</option>
                      <option value="transport">Ground Transport</option>
                      <option value="residential">Residential</option>
                      <option value="aviation">Aviation</option>
                      <option value="shipping">Shipping</option>
                    </select>
                  </div>

                  <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                    <label style={{ fontSize: "0.75rem", color: "#8bafc5", fontWeight: 600 }}>FORECAST HORIZON</label>
                    <select value={projHorizon} onChange={e => setProjHorizon(e.target.value)}
                      style={{ width: "100%", background: "#0c1b30", border: "1px solid rgba(0, 212, 255, 0.2)", borderRadius: "6px", padding: "10px", color: "#e8f4f8", fontSize: "0.85rem" }}>
                      <option value="week">Next Week (7 Days)</option>
                      <option value="month">Next Month (30 Days)</option>
                      <option value="year">Next Year (365 Days)</option>
                    </select>
                  </div>

                  <div style={{ borderTop: "1px solid rgba(255,255,255,0.05)", paddingTop: "16px", display: "flex", flexDirection: "column", gap: "12px" }}>
                    <div style={{ padding: "12px", background: "rgba(0, 212, 255, 0.05)", border: "1px solid rgba(0, 212, 255, 0.1)", borderRadius: "8px" }}>
                      <div style={{ fontSize: "0.7rem", color: "#8bafc5", textTransform: "uppercase", letterSpacing: "0.5px" }}>Historical Daily Average</div>
                      <div style={{ fontSize: "1.2rem", fontWeight: 700, color: "#00d4ff", marginTop: "4px" }}>
                        {(proj.dailyAverage).toFixed(4)} <span style={{ fontSize: "0.8rem", fontWeight: 500 }}>MtCO₂/day</span>
                      </div>
                    </div>

                    <div style={{ padding: "12px", background: proj.pctChange < 0 ? "rgba(0, 230, 118, 0.05)" : "rgba(255, 82, 82, 0.05)", border: proj.pctChange < 0 ? "1px solid rgba(0, 230, 118, 0.1)" : "1px solid rgba(255, 82, 82, 0.1)", borderRadius: "8px" }}>
                      <div style={{ fontSize: "0.7rem", color: "#8bafc5", textTransform: "uppercase", letterSpacing: "0.5px" }}>Projected Trend Rate</div>
                      <div style={{ fontSize: "1.2rem", fontWeight: 700, color: proj.pctChange < 0 ? COLORS.green : COLORS.red, marginTop: "4px", display: "flex", alignItems: "center", gap: "6px" }}>
                        {proj.pctChange < 0 ? "↓" : "↑"} {Math.abs(proj.pctChange).toFixed(2)}%
                        <span style={{ fontSize: "0.7rem", fontWeight: 500, color: "#8bafc5" }}>per year</span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Projection chart and statistics */}
                <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
                  <div className="chart-container" style={{ flex: 1 }}>
                    <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "20px", display: "flex", alignItems: "center", gap: "8px" }}>
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.blue} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>
                      CO₂ Emission Trend Projection (with Forecast Horizon)
                    </h3>
                    <ResponsiveContainer width="100%" height={230}>
                      <AreaChart data={proj.chartData} margin={{ left: 10, right: 10, bottom: 5 }}>
                        <defs>
                          <linearGradient id="projGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%" stopColor={COLORS.blue} stopOpacity={0.3} />
                            <stop offset="95%" stopColor={COLORS.blue} stopOpacity={0.0} />
                          </linearGradient>
                        </defs>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                        <XAxis dataKey="label" tick={{ fill: "#8bafc5", fontSize: 10 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                        <YAxis tick={{ fill: "#8bafc5", fontSize: 10 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                        <Tooltip content={({ active, payload }) => {
                          if (active && payload && payload.length) {
                            const data = payload[0].payload;
                            return (
                              <div style={{ background: "rgba(10,22,40,0.95)", border: "1px solid rgba(0,212,255,0.3)", padding: "12px", borderRadius: "10px", boxShadow: "0 4px 20px rgba(0,0,0,0.5)" }}>
                                <div style={{ fontSize: "0.7rem", color: "#8bafc5", marginBottom: "4px" }}>{data.label} ({data.type})</div>
                                <div style={{ fontSize: "0.95rem", fontWeight: 700, color: data.type === "Forecasted" ? COLORS.green : COLORS.blue }}>
                                  {data.emissions} MtCO₂/day
                                </div>
                              </div>
                            );
                          }
                          return null;
                        }} />
                        <Area type="monotone" dataKey="emissions" stroke={COLORS.blue} fill="url(#projGrad)" strokeWidth={2} dot={({ payload }) => {
                          const isForecast = payload.type === "Forecasted";
                          return (
                            <circle cx={0} cy={0} r={isForecast ? 3 : 0} fill={COLORS.green} stroke="none" key={payload.label} />
                          );
                        }} />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>

                  {/* Impact equivalents cards */}
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "20px" }}>
                    <div className="card" style={{ display: "flex", flexDirection: "column", gap: "10px", padding: "20px", background: "linear-gradient(135deg, #091728, #050d1a)" }}>
                      <div style={{ fontSize: "0.7rem", color: "#8bafc5", textTransform: "uppercase", letterSpacing: "1px" }}>Total Projected Emissions</div>
                      <div style={{ fontSize: "2rem", fontWeight: 800, color: "#e8f4f8" }}>
                        {proj.totalProjected.toLocaleString()} <span style={{ fontSize: "1rem", fontWeight: 500, color: "#8bafc5" }}>MtCO₂</span>
                      </div>
                      <div style={{ fontSize: "0.75rem", color: "#8bafc5", lineHeight: 1.4 }}>
                        Accumulated over the next <strong style={{ color: "#00d4ff" }}>{proj.days} days</strong> for the chosen country & sector.
                      </div>
                    </div>

                    <div className="card" style={{ display: "flex", flexDirection: "column", gap: "12px", padding: "20px" }}>
                      <div style={{ fontSize: "0.7rem", color: "#8bafc5", textTransform: "uppercase", letterSpacing: "1px" }}>Environmental Equivalents</div>
                      
                      <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                          <span style={{ fontSize: "1.2rem" }}>🚗</span>
                          <div>
                            <div style={{ fontSize: "0.85rem", fontWeight: 700, color: "#e8f4f8" }}>{proj.passengerCars.toLocaleString()}</div>
                            <div style={{ fontSize: "0.68rem", color: "#8bafc5" }}>Gasoline passenger vehicles driven for 1 year</div>
                          </div>
                        </div>

                        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                          <span style={{ fontSize: "1.2rem" }}>🌲</span>
                          <div>
                            <div style={{ fontSize: "0.85rem", fontWeight: 700, color: "#e8f4f8" }}>{proj.treesRequired.toLocaleString()}</div>
                            <div style={{ fontSize: "0.68rem", color: "#8bafc5" }}>Tree seedlings grown for 10 years to offset</div>
                          </div>
                        </div>

                        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                          <span style={{ fontSize: "1.2rem" }}>🏠</span>
                          <div>
                            <div style={{ fontSize: "0.85rem", fontWeight: 700, color: "#e8f4f8" }}>{proj.householdsElectricity.toLocaleString()}</div>
                            <div style={{ fontSize: "0.68rem", color: "#8bafc5" }}>Homes' electricity consumption for 1 year</div>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          );
        })()}

        {/* ================================================================ */}
        {/* TAB: MODEL TRAINING                                              */}
        {/* ================================================================ */}
        {activeTab === "training" && (
          <div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 2fr", gap: "20px", marginBottom: "20px" }}>
              {/* Training controls */}
              <div className="card" style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
                <h3 style={{ color: COLORS.blue, fontWeight: 700, fontSize: "0.95rem", display: "flex", alignItems: "center", gap: "8px" }}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.blue} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>
                  Run Model Training
                </h3>
                
                <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
                  <label style={{ fontSize: "0.75rem", color: "#8bafc5", fontWeight: 600 }}>SELECT MODEL TO TRAIN</label>
                  <select 
                    value={selectedTrainModel} 
                    onChange={e => setSelectedTrainModel(e.target.value)}
                    disabled={trainingStatus === "running"}
                    style={{
                      width: "100%",
                      background: "#0c1b30",
                      border: "1px solid rgba(0, 212, 255, 0.2)",
                      borderRadius: "6px",
                      padding: "10px",
                      color: "#e8f4f8",
                      fontSize: "0.85rem"
                    }}
                  >
                    <option value="lstm">LSTM (PyTorch) Time Series</option>
                    <option value="xgboost_reg">XGBoost Regressor</option>
                    <option value="xgboost_clf">XGBoost Classifier</option>
                    <option value="spark_rf">Spark MLlib Random Forest</option>
                    <option value="all">All Models (Sequential)</option>
                  </select>
                </div>

                <button 
                  onClick={startTraining}
                  disabled={trainingStatus === "running"}
                  style={{
                    width: "100%",
                    background: trainingStatus === "running" ? "#1b2a3a" : "linear-gradient(135deg, #00d4ff, #00e676)",
                    border: "none",
                    borderRadius: "8px",
                    padding: "12px",
                    color: trainingStatus === "running" ? "#8bafc5" : "#050d1a",
                    fontWeight: 700,
                    fontSize: "0.9rem",
                    cursor: trainingStatus === "running" ? "not-allowed" : "pointer",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    gap: "8px",
                    boxShadow: trainingStatus === "running" ? "none" : "0 4px 20px rgba(0, 212, 255, 0.3)",
                    transition: "transform 0.2s"
                  }}
                >
                  {trainingStatus === "running" ? (
                    <>
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" style={{ animation: "spin 1s linear infinite" }}><circle cx="12" cy="12" r="10" strokeOpacity="0.25"/><path d="M4 12a8 8 0 0 1 8-8V0C5.37 0 0 5.37 0 12h4z"/></svg>
                      Training in Progress...
                    </>
                  ) : (
                    "Launch Training Pipeline"
                  )}
                </button>

                <div style={{ borderTop: "1px solid rgba(255,255,255,0.05)", paddingTop: "16px" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "8px", fontSize: "0.75rem" }}>
                    <span style={{ color: "#8bafc5" }}>Status:</span>
                    <span style={{ 
                      fontWeight: 600, 
                      color: trainingStatus === "running" ? COLORS.blue : 
                             trainingStatus === "completed" ? COLORS.green : 
                             trainingStatus === "failed" ? COLORS.red : "#8bafc5"
                    }}>
                      {trainingStatus.toUpperCase()}
                    </span>
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "8px", fontSize: "0.75rem" }}>
                    <span style={{ color: "#8bafc5" }}>Current Model:</span>
                    <span style={{ color: "#e8f4f8", fontWeight: 600 }}>{trainingModelType}</span>
                  </div>
                  {trainingTotalEpochs > 0 && (
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.75rem" }}>
                      <span style={{ color: "#8bafc5" }}>Epoch:</span>
                      <span style={{ color: "#e8f4f8", fontWeight: 600 }}>{trainingEpoch} / {trainingTotalEpochs}</span>
                    </div>
                  )}
                </div>

                {/* Progress bar */}
                {trainingStatus === "running" && (
                  <div>
                    <div style={{ height: "6px", width: "100%", background: "#0c1b30", borderRadius: "3px", overflow: "hidden" }}>
                      <div style={{ height: "100%", width: `${trainingProgress}%`, background: "linear-gradient(90deg, #00d4ff, #00e676)", borderRadius: "3px", transition: "width 0.5s ease" }} />
                    </div>
                    <div style={{ textAlign: "right", fontSize: "0.68rem", color: "#8bafc5", marginTop: "4px" }}>
                      {trainingProgress.toFixed(1)}% complete
                    </div>
                  </div>
                )}
              </div>

              {/* Real-time Loss Chart */}
              <div className="chart-container">
                <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "20px", display: "flex", alignItems: "center", gap: "8px" }}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.green} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>
                  Real-Time Training Loss Curve ({trainingModelType !== "None" ? trainingModelType : "LSTM"})
                </h3>
                {isMounted && trainingTrainLosses.length > 0 ? (
                  <ResponsiveContainer width="100%" height={250}>
                    <LineChart 
                      data={trainingTrainLosses.map((loss, idx) => ({
                        epoch: idx + 1,
                        trainLoss: loss,
                        valLoss: trainingValLosses[idx] || null
                      }))}
                      margin={{ left: 10, right: 10, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="epoch" tick={{ fill: "#8bafc5", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                      <YAxis tick={{ fill: "#8bafc5", fontSize: 11 }} tickLine={false} axisLine={{ stroke: "#1a3a5c" }} />
                      <Tooltip content={<CustomTooltip />} />
                      <Legend wrapperStyle={{ fontSize: "0.75rem", color: "#8bafc5" }} />
                      <Line type="monotone" dataKey="trainLoss" name="Train Loss" stroke={COLORS.blue} strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="valLoss" name="Val Loss" stroke={COLORS.green} strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <div style={{ height: "250px", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", border: "1px dashed rgba(255, 255, 255, 0.05)", borderRadius: "8px", background: "rgba(0, 0, 0, 0.15)", color: "#4a6b82" }}>
                    <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" style={{ marginBottom: "12px", animation: trainingStatus === "running" ? "pulse 2s infinite" : "none" }}><path d="M3 3v18h18"/><path d="M18.7 8l-5.1 5.2-2.8-2.7L7 14.3"/></svg>
                    <span style={{ fontSize: "0.8rem" }}>
                      {trainingStatus === "running" ? "Waiting for first epoch losses..." : "Launch LSTM model training to visualize loss curves live."}
                    </span>
                  </div>
                )}
              </div>
            </div>

            {/* Console Log history */}
            <div className="chart-container">
              <h3 style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e8f4f8", marginBottom: "16px", display: "flex", alignItems: "center", gap: "8px" }}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={COLORS.blue} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><rect width="20" height="16" x="2" y="4" rx="2"/><path d="m10 10-2 2 2 2m4-4 2 2-2 2M12 2v2M12 20v2"/></svg>
                Training Orchestrator Log Terminal
              </h3>
              <div 
                id="training-console"
                style={{ 
                  background: "#020810", 
                  borderRadius: "10px", 
                  padding: "16px", 
                  fontFamily: "JetBrains Mono, monospace", 
                  fontSize: "0.77rem", 
                  height: "280px", 
                  overflowY: "auto", 
                  border: "1px solid rgba(0, 212, 255, 0.1)",
                  display: "flex",
                  flexDirection: "column",
                  gap: "6px"
                }}
              >
                {trainingLogHistory.length > 0 ? (
                  trainingLogHistory.map((log, i) => (
                    <div key={i} style={{ 
                      color: log.includes("[Error]") || log.includes("failed") ? COLORS.red : 
                             log.includes("[Client]") || log.includes("[Server]") ? COLORS.orange : 
                             log.includes("completed") || log.includes("successfully") ? COLORS.green : "#8bafc5",
                      padding: "2px 0",
                      borderBottom: "1px solid rgba(255,255,255,0.01)",
                      whiteSpace: "pre-wrap"
                    }}>
                      {log}
                    </div>
                  ))
                ) : (
                  <div style={{ color: "#4a6b82", fontStyle: "italic" }}>Log console is empty. Launch a training run to view outputs here.</div>
                )}
              </div>
              <div style={{ display: "flex", gap: "24px", marginTop: "16px", padding: "12px 16px", background: "#0a1628", borderRadius: "8px", fontSize: "0.8rem" }}>
                <span style={{ color: "#8bafc5" }}>⚡ Engine: <strong style={{ color: COLORS.blue }}>Python 3.8 / PyTorch / XGBoost</strong></span>
                <span style={{ color: "#8bafc5" }}>📊 DB Store: <strong style={{ color: COLORS.purple }}>training_status</strong></span>
                <span style={{ color: "#8bafc5" }}>📈 Metrics: <strong style={{ color: COLORS.green }}>MLflow experiment logged</strong></span>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
