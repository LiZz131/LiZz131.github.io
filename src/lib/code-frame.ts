import type { ShikiTransformer } from 'shiki';

function langLabel(lang: string): string {
	const key = lang.trim().toLowerCase();
	if (!key || key === 'plaintext' || key === 'text' || key === 'txt') return '';
	return lang;
}

export function transformerCodeFrame(): ShikiTransformer {
	return {
		name: 'code-frame',
		root(root) {
			const [pre] = root.children;
			if (!pre || pre.type !== 'element' || pre.tagName !== 'pre') return;

			const rawLang = String(this.options.lang ?? pre.properties?.dataLanguage ?? '');
			if (rawLang.trim().toLowerCase() === 'mermaid') return;

			const lang = langLabel(rawLang);
			root.children = [
				{
					type: 'element',
					tagName: 'div',
					properties: { class: 'code-block' },
					children: [
						{
							type: 'element',
							tagName: 'div',
							properties: { class: 'code-toolbar' },
							children: [
								{
									type: 'element',
									tagName: 'span',
									properties: { class: 'code-lang' },
									children: lang ? [{ type: 'text', value: lang }] : [],
								},
								{
									type: 'element',
									tagName: 'button',
									properties: {
										type: 'button',
										class: 'code-copy',
										ariaLabel: 'Copy',
									},
									children: [{ type: 'text', value: 'Copy' }],
								},
							],
						},
						pre,
					],
				},
			];
		},
	};
}
