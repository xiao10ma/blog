import type { UserConfig } from '~/types'

export const userConfig: Partial<UserConfig> = {
  site: {
    title: '马梓培的博客',
    subtitle: "Zipei Ma's Blog",
    author: 'Zipei Ma',
    description: '好好学习，天天向上',
    website: 'https://xiao10ma.github.io/blog/',
    pageSize: 5,
    socialLinks: [
      {
        name: 'github',
        href: 'https://github.com/xiao10ma',
      },
      {
        name: 'email',
        href: 'mailto:zpma25@m.fudan.edu.cn',
      },
      {
        name: 'rss',
        href: '/blog/atom.xml',
      },
    ],
    navLinks: [
      {
        name: 'Posts',
        href: '/blog/',
      },
      {
        name: 'About',
        href: '/blog/about',
      },
      {
        name: 'Home',
        href: 'https://xiao10ma.github.io/',
      },
    ],
    categoryMap: [],
  },
  appearance: {
    theme: 'system',
    locale: 'zh-cn',
  },
  seo: {
    twitter: '',
  },
  latex: {
    katex: true,
  },
}
