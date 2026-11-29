import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests', outputDir: '../outputs/ui-tests', timeout: 60000,
  fullyParallel: false, workers: 1,
  use: { baseURL: process.env.CELERIS_RESEARCH_URL || 'http://127.0.0.1:8000', channel: process.platform === 'win32' ? 'msedge' : undefined, headless: true, screenshot: 'only-on-failure', trace: 'retain-on-failure' },
});
