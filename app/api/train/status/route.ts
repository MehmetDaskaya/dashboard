// =============================================================================
// app/api/train/status/route.ts
// API Endpoint — Fetches active ML training progress status
// =============================================================================
// GET /api/train/status
//   → Returns the current training status (epoch, losses, progress, etc.)
// =============================================================================

import { NextRequest, NextResponse } from "next/server";
import fs from "fs";
import path from "path";

const MONGO_URI = process.env.MONGODB_URI ?? "mongodb://admin:password@localhost:27017/carbon_footprint?authSource=admin";
const DB_NAME   = "carbon_footprint";

export async function GET(request: NextRequest) {
  // Read training.log if it exists
  let consoleLogs: string[] = [];
  try {
    const rootDir = path.resolve(process.cwd(), "..");
    const logFile = path.join(rootDir, "ml", "training.log");
    if (fs.existsSync(logFile)) {
      const fileContent = fs.readFileSync(logFile, "utf-8");
      const lines = fileContent.split("\n");
      consoleLogs = lines.slice(-60); // Get last 60 lines
    }
  } catch (err) {
    console.warn("Could not read training.log:", err);
  }

  try {
    const { MongoClient } = await import("mongodb");
    const client = new MongoClient(MONGO_URI);
    await client.connect();

    const db         = client.db(DB_NAME);
    const collection = db.collection("training_status");

    const statusDoc = await collection.findOne({ _id: "status" as any });

    await client.close();

    if (!statusDoc) {
      return NextResponse.json({
        success: true,
        data: {
          status: "idle",
          model_type: "None",
          message: "No training has been run yet.",
          console_logs: consoleLogs
        }
      });
    }

    return NextResponse.json({
      success: true,
      data: {
        ...statusDoc,
        console_logs: consoleLogs
      }
    });

  } catch (error) {
    console.warn("No MongoDB connection for training status:", (error as Error).message);
    
    return NextResponse.json({
      success: true,
      data: {
        status: "idle",
        model_type: "None",
        message: "Offline demo mode — No MongoDB connection. Check your Docker containers.",
        console_logs: consoleLogs
      }
    });
  }
}
