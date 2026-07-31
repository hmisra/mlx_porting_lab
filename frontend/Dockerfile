# ============================================
# Stage 1: Builder (for production builds)
# ============================================
FROM node:25-alpine AS builder

WORKDIR /app

COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci

COPY frontend .

# Ensure public directory exists (prevents COPY failures in production stage)
RUN mkdir -p /app/public

# NEXT_PUBLIC_* values are inlined into the client bundle at BUILD time, so the
# API URL the browser will use must be provided here (not as a runtime env).
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL

# Build the Next.js application (produces .next folder)
RUN npm run build

# ============================================
# Stage 2: Development image
# ============================================
FROM node:25-alpine AS development

WORKDIR /app

# Copy package files
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci

# Copy source code (will be overridden by volume in dev)
COPY frontend .

EXPOSE 3000

# Default to dev server with hot reload
CMD ["npm", "run", "dev"]

# ============================================
# Stage 3: Production image (small & secure) - Standalone
# ============================================
FROM node:25-alpine AS production

WORKDIR /app

ENV NODE_ENV=production
ENV NEXT_TELEMETRY_DISABLED=1

# Copy standalone server output (much smaller & cleaner)
# Note: Standalone output puts server.js and necessary files at the root of the standalone folder
COPY --from=builder /app/.next/standalone ./
COPY --from=builder /app/.next/static ./.next/static

# Copy public assets
COPY --from=builder /app/public ./public

# Create non-root user
RUN addgroup --system --gid 1001 nodejs && \
    adduser --system --uid 1001 nextjs

USER nextjs

EXPOSE 3000

# Standalone mode uses server.js
CMD ["node", "server.js"]
