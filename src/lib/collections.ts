import { getCollection } from 'astro:content';

export async function publishedNotes() {
	const notes = await getCollection('notes', (entry) => !entry.data.draft);
	return notes.sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
}

export async function publishedEssays() {
	const essays = await getCollection('essays', (entry) => !entry.data.draft);
	return essays.sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
}
