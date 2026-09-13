FROM node:22-alpine
WORKDIR /workspace
RUN corepack enable
COPY . .
RUN pnpm install --no-frozen-lockfile
CMD ["pnpm", "--filter", "@forex-ai/workers", "start"]

