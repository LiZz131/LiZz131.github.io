// @ts-check
import { defineConfig } from 'astro/config';
import { transformerCodeFrame } from './src/lib/code-frame.ts';

export default defineConfig({
	site: 'https://lizz131.github.io',
	markdown: {
		syntaxHighlight: {
			type: 'shiki',
			excludeLangs: ['math', 'mermaid'],
		},
		shikiConfig: {
			theme: 'github-light',
			transformers: [transformerCodeFrame()],
		},
	},
});
