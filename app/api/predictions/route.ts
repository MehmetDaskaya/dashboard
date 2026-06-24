// =============================================================================
// app/api/predictions/route.ts
// API Endpoint — ML Model Predictions
// =============================================================================
// GET /api/predictions?model=LSTM&country=CN
//   → Returns predictions from the MongoDB ml_predictions collection
// =============================================================================

import { NextRequest, NextResponse } from "next/server";

const MONGO_URI  = process.env.MONGODB_URI ?? "mongodb://admin:password@localhost:27017/carbon_footprint?authSource=admin";
const DB_NAME    = "carbon_footprint";
const COLLECTION = "ml_predictions";

export async function GET(request: NextRequest) {
  const searchParams = request.nextUrl.searchParams;
  const model   = searchParams.get("model");
  const country = searchParams.get("country");
  const limit   = parseInt(searchParams.get("limit") ?? "50");

  try {
    const { MongoClient } = await import("mongodb");
    const client = new MongoClient(MONGO_URI);
    await client.connect();

    const db = client.db(DB_NAME);
    const collection = db.collection(COLLECTION);

    const filter: Record<string, string> = {};
    if (model)   filter["model_type"] = model;
    if (country) filter["country"]    = country;

    const predictions = await collection
      .find(filter)
      .sort({ prediction_date: -1 })
      .limit(limit)
      .toArray();

    await client.close();

    return NextResponse.json({ success: true, count: predictions.length, data: predictions, source: "mongodb" });

  } catch (error) {
    // Demo data: realistic ML predictions
    console.warn("No MongoDB connection:", (error as Error).message);

    return NextResponse.json({
      success: true,
      data: generateDemoPredictions(country, model, limit),
      source: "demo",
      note: "Demo mode — Running without MongoDB"
    });
  }
}

/**
 * Demo ML prediction data — contains realistic values
 * LSTM model predictions: 7-day output from 30-day input
 */
function generateDemoPredictions(country: string | null, model: string | null, limit: number) {
  const models    = model   ? [model]   : ["LSTM", "XGBoost_Regression", "SparkMLlib_RandomForest"];
  const countries = country ? [country] : ["CN", "US", "IN", "TR"];
  const predictions = [];

  for (let i = 0; i < limit; i++) {
    const date = new Date();
    date.setDate(date.getDate() - i);

    const c = countries[i % countries.length];
    const m = models[i % models.length];

    predictions.push({
      prediction_date: date.toISOString(),
      model_type:      m,
      country:         c,
      actual:          parseFloat((Math.random() * 2.5 + 0.05).toFixed(4)),
      predicted:       parseFloat((Math.random() * 2.5 + 0.05).toFixed(4)),
      mae:             parseFloat((Math.random() * 0.05 + 0.02).toFixed(4)),
    });
  }

  return predictions;
}
