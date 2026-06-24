// =============================================================================
// app/api/train/start/route.ts
// API Endpoint — Starts ML Model Training in Background
// =============================================================================
// POST /api/train/start
//   Body: { model: "all" | "lstm" | "xgboost_reg" | "xgboost_clf" | "spark_rf" }
// =============================================================================

import { NextRequest, NextResponse } from "next/server";
import { spawn } from "child_process";
import path from "path";
import fs from "fs";

const MONGO_URI = process.env.MONGODB_URI ?? "mongodb://admin:password@localhost:27017/carbon_footprint?authSource=admin";
const DB_NAME   = "carbon_footprint";

export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    const model = body.model || "all"; 
    
    // Resolve path to project root
    const rootDir = path.resolve(process.cwd(), ".."); 
    const pythonScript = path.join(rootDir, "ml", "train_all.py");
    
    // Command line arguments based on user choices (use -u for unbuffered output)
    const args = ["-u", pythonScript, `--model`, model];
    
    // Default flag skips to prevent blocking on spark/lstm unless explicitly chosen
    if (model !== "spark_rf" && model !== "all") {
      args.push("--skip-spark");
    }
    if (model !== "lstm" && model !== "all") {
      args.push("--skip-lstm");
    }
    
    console.log(`[Training Trigger] Spawning python3 ${args.join(" ")}`);
    
    // Open a log file to capture stdout/stderr
    const logFile = path.join(rootDir, "ml", "training.log");
    const out = fs.openSync(logFile, "w");
    
    // Spawn the child process asynchronously in background
    const child = spawn("python3", args, {
      cwd: rootDir,
      detached: true,
      stdio: ["ignore", out, out]
    });
    
    // Detach the child process completely so it survives server restarts
    child.unref(); 
    
    // Initialize MongoDB status with starting state
    const { MongoClient } = await import("mongodb");
    const client = new MongoClient(MONGO_URI);
    await client.connect();
    const db = client.db(DB_NAME);
    const collection = db.collection("training_status");
    
    let modelName = "All Models";
    if (model === "lstm") modelName = "LSTM (PyTorch)";
    if (model === "xgboost_reg") modelName = "XGBoost Regressor";
    if (model === "xgboost_clf") modelName = "XGBoost Classifier";
    if (model === "spark_rf") modelName = "Spark MLlib RF";
    
    await collection.updateOne(
      { _id: "status" as any },
      { 
        $set: { 
          model_type: modelName,
          status: "running",
          epoch: 0,
          total_epochs: (model === "lstm" || model === "all") ? 50 : 0,
          progress_percentage: 0.0,
          message: `Spawning background python process... (PID ${child.pid})`,
          train_losses: [],
          val_losses: [],
          updated_at: new Date()
        } 
      },
      { upsert: true }
    );
    
    await client.close();
    
    return NextResponse.json({ 
      success: true, 
      pid: child.pid, 
      message: `Training ${modelName} started successfully in the background.` 
    });
  } catch (error) {
    console.error("Error starting training:", error);
    return NextResponse.json({ 
      success: false, 
      error: (error as Error).message 
    }, { status: 500 });
  }
}
