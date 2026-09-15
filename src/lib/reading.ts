export function readingStats(markdown: string): {
	chars: number;
	minutes: number;
	charsLabel: string;
	minutesLabel: string;
} {
	const cjk = markdown.match(/[\u4e00-\u9fff]/g)?.length ?? 0;
	const latin = markdown.replace(/[\u4e00-\u9fff]/g, " ").match(/[A-Za-z0-9_]+/g)?.length ?? 0;
	const chars = cjk + latin;
	const minutes = Math.max(1, Math.round(cjk / 400 + latin / 200));
	return {
		chars,
		minutes,
		charsLabel: formatCount(chars),
		minutesLabel: `${minutes} 分钟`,
	};
}

function formatCount(n: number): string {
	if (n >= 1000) {
		return `${(n / 1000).toFixed(1).replace(/\.0$/, "")}k`;
	}
	return String(n);
}
