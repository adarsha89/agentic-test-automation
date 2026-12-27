import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { can, usePlace } from '../App';
import { api, upload } from '../api';
import type { Knowledge } from '../types';
import { Field, Problem } from '../ui';

const WORDS = { waiting: 'Waiting', indexing: 'Indexing', ready: 'Ready', failed: 'Failed' };
const TYPES = '.md,.txt,.pdf,.json,.html,.csv';

export function KnowledgePage() {
  const { base, workspace, role } = usePlace();
  const queries = useQueryClient();
  const [done, setDone] = useState('');
  const files = useQuery({
    queryKey: ['knowledge', workspace.id],
    queryFn: () => api<Knowledge[]>('GET', `${base}/uploads`),
    refetchInterval: (q) =>
      q.state.data?.some((k) => k.status === 'waiting' || k.status === 'indexing') ? 2_000 : 15_000,
  });
  const reload = () => queries.invalidateQueries({ queryKey: ['knowledge', workspace.id] });
  const add = useMutation({
    mutationFn: async ({ list, replaces }: { list: File[]; replaces?: string }) => {
      const problems: string[] = [];
      for (const file of list)
        await upload(base, file, 'knowledge', replaces).catch((e: Error) => problems.push(e.message));
      if (problems.length) throw new Error(problems.join(' '));
      setDone(`${list.length} file${list.length > 1 ? 's' : ''} uploaded`);
    },
    onSettled: reload,
  });
  const remove = useMutation({
    mutationFn: (id: string) => api('DELETE', `${base}/uploads/${id}`),
    onSettled: reload,
  });
  const admin = can(role, 'admin');
  return (
    <>
      <h1>Additional Knowledge</h1>
      <p>Documents about your application: rules, limits, messages. The agents search them when they plan and write tests.</p>
      {admin && (
        <div className="card">
          <Field label="Add files" hint="Markdown, text, PDF, JSON list, HTML or CSV, up to 20 MB each">
            {(props) => (
              <input {...props} type="file" multiple accept={TYPES} disabled={add.isPending}
                onChange={(e) => { const list = [...(e.target.files ?? [])]; e.target.value = ''; if (list.length) add.mutate({ list }); }} />
            )}
          </Field>
          <p role="status">{add.isPending ? 'Uploading…' : done}</p>
        </div>
      )}
      <Problem error={files.error ?? add.error ?? remove.error} />
      {files.data?.length === 0 && <p className="muted">No files yet.</p>}
      {!!files.data?.length && (
        <div className="card scroll">
          <table>
            <thead><tr><th>File</th><th>Size</th><th>Status</th>{admin && <th>Actions</th>}</tr></thead>
            <tbody>
              {files.data.map((k) => (
                <tr key={k.id}>
                  <td>{k.name}</td>
                  <td>{Math.max(1, Math.round(k.size / 1000)).toLocaleString()} KB</td>
                  <td><span className={`status ${k.status}`}>{WORDS[k.status]}</span> {k.status === 'ready' ? <small>{k.chunks} passages</small> : k.error}</td>
                  {admin && (
                    <td className="row">
                      <label className="button">
                        Replace
                        <input type="file" className="skip" accept={TYPES} aria-label={`Replace ${k.name}`}
                          onChange={(e) => { const list = [...(e.target.files ?? [])]; e.target.value = ''; if (list.length) add.mutate({ list, replaces: k.id }); }} />
                      </label>
                      <button className="danger" aria-label={`Delete ${k.name}`} onClick={() => remove.mutate(k.id)}>Delete</button>
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
