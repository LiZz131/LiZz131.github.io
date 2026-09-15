export const site = {
	nameEn: 'Bingzhuo Li',
	nameZh: '李炳卓',
	title: 'Bingzhuo Li',
	description:
		'Undergraduate at the School of Software, Nanjing University. Public notes on computer systems and the software around machine learning.',
	affiliation: 'Undergraduate, School of Software, Nanjing University (enrolled 2023)',
	sentence:
		'I keep public notes on computer systems and the software around machine learning.',
	email: 'bingzhuoli@smail.nju.edu.cn',
	github: 'https://github.com/LiZz131',
	zhihu: 'https://www.zhihu.com/people/lbz-6-98',
	url: 'https://lizz131.github.io',
	utterancesRepo: 'LiZz131/LiZz131.github.io',
} as const;

export function formatDate(date: Date): string {
	return date.toISOString().slice(0, 10);
}
