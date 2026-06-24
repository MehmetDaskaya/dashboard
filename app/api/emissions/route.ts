// =============================================================================
// app/api/emissions/route.ts
// API Endpoint — Emission Data from MongoDB
// =============================================================================
// This API route fetches emission data from the emissions_timeseries
// collection in MongoDB and returns it to the dashboard as JSON.
//
// GET /api/emissions?country=CN&sector=Power&limit=100
//   → Returns the last 100 records from emissions_timeseries collection
//
// Returns sample data (demo mode) if MongoDB connection is unavailable
// =============================================================================

import { NextRequest, NextResponse } from "next/server";

// MongoDB connection string — fetched from environment variable
// Must match the MongoDB service in docker-compose.yml
const MONGO_URI = process.env.MONGODB_URI ?? "mongodb://admin:password@localhost:27017/carbon_footprint?authSource=admin";
const DB_NAME   = "carbon_footprint";
const COLLECTION = "emissions_timeseries";

/**
 * GET Handler — Returns emission data
 * 
 * Query parameters:
 *   - country: ISO 3166-1 alpha-2 code (e.g. CN, US, TR)
 *   - sector:  Emission sector (e.g. Power, Ground Transport)
 *   - limit:   Maximum records to return (default: 100)
 *   - from:    Start date (YYYY-MM-DD)
 *   - to:      End date (YYYY-MM-DD)
 */
export async function GET(request: NextRequest) {
  // Get query parameters
  const searchParams = request.nextUrl.searchParams;
  const country = searchParams.get("country") ?? undefined;
  const sector  = searchParams.get("sector")  ?? undefined;
  const limit   = parseInt(searchParams.get("limit") ?? "100");

  try {
    // Try to connect to MongoDB
    // Note: Node.js mongodb driver is used instead of pymongo
    const { MongoClient } = await import("mongodb");
    const client = new MongoClient(MONGO_URI);
    await client.connect();

    const db         = client.db(DB_NAME);
    const collection = db.collection(COLLECTION);

    // Create query filter
    const filter: Record<string, string> = {};
    if (country) filter["metadata.country"] = country;
    if (sector)  filter["metadata.sector"]  = sector;

    // Get the last 'limit' records sorted by time
    const records = await collection
      .find(filter)
      .sort({ timestamp: -1 })  // Sort from newest to oldest
      .limit(limit)
      .toArray();

    await client.close();

    return NextResponse.json({
      success: true,
      count:   records.length,
      data:    records,
      source:  "mongodb",
    });

  } catch (error) {
    // MongoDB connection error — returns sample data (demo mode)
    // This allows the dashboard to run without MongoDB
    console.warn("No MongoDB connection, returning sample data:", (error as Error).message);

    const sampleData = generateSampleData(country, sector, limit);

    return NextResponse.json({
      success: true,
      count:   sampleData.length,
      data:    sampleData,
      source:  "demo",  // Frontend can see this flag
      note:    "No MongoDB connection. Start the docker cluster: docker-compose up -d",
    });
  }
}

/**
 * Generates realistic sample data for demo mode
 * Allows the dashboard to function without MongoDB
 */
function generateSampleData(country?: string, sector?: string, limit: number = 100) {
  const countries = country ? [country] : ["CN", "US", "IN", "TR", "DE"];
  const sectors   = sector  ? [sector]  : ["Power", "Ground Transport", "Industry"];

  const baseEmissions: Record<string, number> = {
    CN: 2.5, US: 1.8, IN: 0.8, DE: 0.15, TR: 0.09
  };

  const records = [];
  const today   = new Date();

  for (let i = 0; i < limit; i++) {
    const date    = new Date(today);
    date.setDate(date.getDate() - i);

    const c = countries[Math.floor(Math.random() * countries.length)];
    const s = sectors[Math.floor(Math.random() * sectors.length)];
    const base = (baseEmissions[c] ?? 0.1) * (0.5 + Math.random());

    records.push({
      timestamp:    date.toISOString(),
      metadata:     { country: c, sector: s },
      mtco2_per_day: parseFloat(base.toFixed(4)),
      data_source:  "demo",
      processed_at: new Date().toISOString(),
    });
  }

  return records;
}
