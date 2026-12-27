import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter } from 'react-router';
import { ApiError } from './api';
import { App } from './App';
import { signIn, signUp, start } from './auth';
import './app.css';

const root = createRoot(document.getElementById('root') as HTMLElement);
const queries = new QueryClient({
  defaultOptions: {
    queries: {
      retry: (count, error) => count < 2 && error instanceof ApiError && error.status === 0,
      staleTime: 5_000,
    },
  },
});

start()
  .then((user) => {
    root.render(
      <StrictMode>
        {user ? (
          <QueryClientProvider client={queries}>
            <BrowserRouter>
              <App />
            </BrowserRouter>
          </QueryClientProvider>
        ) : (
          <main>
            <div className="card">
              <h1>Agentic QA</h1>
              <p>
                Give it a user story. It explores your test application, writes Playwright tests,
                runs them, explains failures and opens a pull request. You approve every step.
              </p>
              <div className="row">
                <button className="main" onClick={() => void signIn()}>
                  Sign in
                </button>
                <button onClick={() => void signUp()}>Create an account</button>
              </div>
            </div>
          </main>
        )}
      </StrictMode>,
    );
  })
  .catch(() => {
    root.render(
      <main>
        <p className="problem" role="alert">
          The app can’t reach its server or the sign-in service. Reload the page in a minute.
        </p>
      </main>,
    );
  });
