import type { NextConfig } from 'next';

const nextConfig: NextConfig = {
  output: 'standalone',           // Enables smaller, optimized Docker builds
  experimental: {
    typedRoutes: true,
  },
};

export default nextConfig;
