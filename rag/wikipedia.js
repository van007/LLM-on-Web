// Wikipedia search: the only thing the app sends off the device, and only
// when the user turns on the W button. Wikipedia's API allows CORS (origin=*).
const API = 'https://en.wikipedia.org/w/api.php';
const MAX_CHARS = 900; // per article: keeps the small model's prompt short

export async function searchWikipedia(query, limit = 3) {
    const params = new URLSearchParams({
        action: 'query', format: 'json', formatversion: '2', origin: '*',
        generator: 'search', gsrsearch: query, gsrlimit: String(limit),
        prop: 'extracts|info', inprop: 'url', exintro: '1', explaintext: '1', exlimit: String(limit)
    });
    const response = await fetch(`${API}?${params}`);
    if (!response.ok) throw new Error(`Wikipedia returned ${response.status}`);
    const pages = ((await response.json()).query?.pages || [])
        .filter(page => page.extract)
        .sort((a, b) => a.index - b.index);

    const context = pages.length === 0 ? '' : 'WIKIPEDIA:\n========\n\n' + pages.map((page, i) => {
        const text = page.extract.length > MAX_CHARS ? page.extract.slice(0, MAX_CHARS) + '…' : page.extract;
        return `[Wikipedia ${i + 1}: ${page.title}]\n${text}\n`;
    }).join('\n') + '========\n';

    return {
        context,
        sources: pages.map(page => ({ name: `Wikipedia: ${page.title}`, url: page.fullurl }))
    };
}
