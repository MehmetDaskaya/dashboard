// =============================================================================
// app/layout.tsx
// Next.js Root Layout — Dashboard'un temel HTML yapısı
// =============================================================================
// Bu dosya tüm sayfalar için ortak HTML yapısını tanımlar:
// - <html> ve <body> etiketleri
// - Global font (Inter)
// - Meta etiketleri (SEO)
// - Global CSS import
// =============================================================================

import type { Metadata } from "next";
import "./globals.css";

// Next.js'in SEO metadata API'si
// Her sayfa bu metadata'yı override edebilir
export const metadata: Metadata = {
  title: "Carbon Footprint Prediction System | BigData Dashboard",
  description:
    "Real-time carbon footprint prediction dashboard using Apache Kafka, Spark Structured Streaming, MongoDB, and LSTM/XGBoost ML models. BDA5011 Big Data Analytics — Mehmet Daşkaya.",
  keywords: [
    "carbon footprint", "big data", "apache kafka", "apache spark",
    "mongodb", "lstm", "xgboost", "machine learning", "sustainability"
  ],
  authors: [{ name: "Mehmet Daşkaya" }],
  openGraph: {
    title: "Carbon Footprint Prediction System",
    description: "Scalable AI-Driven Sustainability Analytics Platform",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        {/* Preconnect: Google Fonts bağlantısını önceden kur (performans) */}
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        {/* Inter ve JetBrains Mono fontlarını yükle */}
        <link
          href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap"
          rel="stylesheet"
        />
        {/* Favicon — karbon ayak izi teması */}
        <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🌍</text></svg>" />
      </head>
      <body>
        {/* children: her sayfanın içeriği burada render edilir */}
        {children}
      </body>
    </html>
  );
}
