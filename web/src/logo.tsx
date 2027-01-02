import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { api } from './api';
import { Field, Problem } from './ui';

const MAX_LOGO = 150_000; // bytes, as the server's MAX_LOGO
const TYPES = ['image/png', 'image/jpeg', 'image/webp'];

/** A data: URL, or null. The sign-in token can't be sent by an <img>, so it is fetched here. */
export const useLogo = (org: string, enabled = true) =>
  useQuery({
    queryKey: ['logo', org],
    queryFn: async () => (await api<{ logo: string | null }>('GET', `/orgs/${org}/logo`)).logo ?? null,
    staleTime: 5 * 60_000,
    enabled,
  });

const read = (file: File) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(new Error(`${file.name} could not be read.`));
    reader.readAsDataURL(file);
  });

const loads = (url: string) =>
  new Promise<boolean>((resolve) => {
    const image = new Image();
    image.onload = () => resolve(true);
    image.onerror = () => resolve(false);
    image.src = url;
  });

export function LogoCard({ org, admin }: { org: string; admin: boolean }) {
  const queries = useQueryClient();
  const saved = useLogo(org);
  const [chosen, choose] = useState<{ name: string; url: string } | null>(null);
  const [problem, setProblem] = useState('');
  const store = useMutation({
    mutationFn: async (logo: string | null) => {
      await (logo ? api('PUT', `/orgs/${org}/logo`, { logo }) : api('DELETE', `/orgs/${org}/logo`));
      return logo;
    },
    onSuccess: (logo) => {
      queries.setQueryData(['logo', org], logo); // the header changes at once
      choose(null);
    },
  });
  const pick = async (file: File | undefined) => {
    if (!file) return;
    store.reset();
    let found = !TYPES.includes(file.type) ? 'is not a PNG, JPEG or WebP image'
      : file.size > MAX_LOGO ? `has ${Math.ceil(file.size / 1000).toLocaleString()} KB; the most is ${MAX_LOGO / 1000} KB`
      : '';
    const url = found ? '' : await read(file).catch(() => '');
    if (!found && !(url && (await loads(url)))) found = 'is not an image that can be shown';
    setProblem(found && `${file.name} ${found}.`);
    if (!found) choose({ name: file.name, url });
  };
  const shown = chosen?.url ?? saved.data;
  return (
    <section className="card" aria-label="Company logo">
      <h2>Company logo</h2>
      <p className="muted">Optional. Shown at the top of every page, to everyone in this organisation and in all its workspaces.</p>
      {shown ? <p><img className="logo large" src={shown} alt="Company logo" /></p> : !saved.isPending && !saved.error && <p>No logo added.</p>}
      {chosen && <p>{chosen.name} <span className="muted">(not saved yet)</span></p>}
      {admin && (
        <>
          <Field label={shown ? 'Replace the logo' : 'Add a logo'} hint={`PNG, JPEG or WebP, up to ${MAX_LOGO / 1000} KB. A wide logo at least 80 pixels high looks best.`}>
            {(props) => <input {...props} type="file" accept={TYPES.join(',')} disabled={store.isPending} onChange={(e) => { const input = e.target; void pick(input.files?.[0]).finally(() => { input.value = ''; }); }} />}
          </Field>
          <Problem error={problem} />
          <div className="row">
            {chosen && <button type="button" className="main" disabled={store.isPending} onClick={() => store.mutate(chosen.url)}>Save logo</button>}
            {chosen && <button type="button" disabled={store.isPending} onClick={() => { setProblem(''); choose(null); }}>Cancel</button>}
            {!chosen && saved.data && <button type="button" className="danger" disabled={store.isPending} onClick={() => { setProblem(''); store.mutate(null); }}>Remove logo</button>}
          </div>
        </>
      )}
      <Problem error={saved.error ?? store.error} />
      {store.isSuccess && !chosen && <p role="status" className="good">{store.data ? 'Logo saved.' : 'Logo removed.'}</p>}
    </section>
  );
}
