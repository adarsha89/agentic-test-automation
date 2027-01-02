// Runs at CloudFront before every request (runtime cloudfront-js-2.0).
function handler(event) {
  const request = event.request;
  // No API yet. 503 makes the web app say "offline right now" (web/src/api.ts, isOffline).
  if (request.uri === '/api' || request.uri.startsWith('/api/')) {
    return {
      statusCode: 503,
      statusDescription: 'Service Unavailable',
      headers: {
        'content-type': { value: 'application/json' },
        'cache-control': { value: 'no-store' },
      },
      body: '{"detail":"The app is offline right now."}',
    };
  }
  // Page addresses (/orgs/…, /signed-in) are all index.html; files have a dot in their name.
  // Not CloudFront's "answer 404 with index.html": that would also hide the API's own 404.
  if (!request.uri.split('/').pop().includes('.')) request.uri = '/index.html';
  return request;
}
