FROM node:22-alpine
WORKDIR /workspace
RUN corepack enable
COPY . .
RUN pnpm install --no-frozen-lockfile
RUN pnpm --filter @forex-ai/dashboard build
CMD ["pnpm", "--filter", "@forex-ai/dashboard", "start"]

