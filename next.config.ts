import type { NextConfig } from "next";
import path from "path";

// turbopack.root → kök dizini dashboard'un kendi klasörü olarak sabitle
// Bu sayede üst dizindeki package-lock.json dosyası dikkate alınmaz
const nextConfig: NextConfig = {
  turbopack: {
    root: path.resolve(__dirname),
  },
};

export default nextConfig;
