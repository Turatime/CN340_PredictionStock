// Same-origin API served by server/app.py. No Supabase credentials in the browser.
const routes = { overview: 'overview', log: 'predictions', portfolio: 'trading', system: 'system' };

export async function loadPage(page, ticker) {
    if (!(page in routes) || !['ADVANC', 'KBANK'].includes(ticker)) {
        throw new Error('Invalid page or ticker');
    }
    const response = await fetch(`/api/pages/${routes[page]}?ticker=${encodeURIComponent(ticker)}`);
    if (!response.ok) throw new Error(`API ${response.status}`);
    return response.json();
}