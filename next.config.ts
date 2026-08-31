import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  async rewrites() {
    return [
      {
        source: "/run",
        destination: "http://127.0.0.1:5000/run",
      },
      {
        source: "/upload",
        destination: "http://127.0.0.1:5000/upload",
      },
      {
        source: "/status",
        destination: "http://127.0.0.1:5000/status",
      },
      {
        source: "/live_transcript",
        destination: "http://127.0.0.1:5000/live_transcript",
      },
      {
        source: "/download/:path*",
        destination: "http://127.0.0.1:5000/download/:path*",
      },
      {
        source: "/socket.io/:path*",
        destination: "http://127.0.0.1:5000/socket.io/:path*",
      },
    ];
  },
};

export default nextConfig;
