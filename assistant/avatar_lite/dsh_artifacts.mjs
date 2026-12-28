import { constants } from 'node:fs';
import { open, realpath } from 'node:fs/promises';
import { join } from 'node:path';

export const name = 'avatar-artifacts';
export const inject = ['tools'];

export async function apply(ctx) {
  const root = await realpath(process.cwd());
  const allowed = new Set(['web_search', 'avatar_write_artifact']);
  ctx.tools.guard(({ name }) => allowed.has(name) ? undefined : 'This tool is not available to avatar tasks.');
  ctx.tools.register({
    name: 'avatar_write_artifact',
    description: 'Write one self-contained text artifact in this task, and return its filename.',
    parameters: {
      type: 'object', required: ['filename', 'content'], additionalProperties: false,
      properties: {filename: {type: 'string'}, content: {type: 'string'}},
    },
    output: {schema: {type: 'string'}, render: (_args, value) => [{type:'text', text:value}]},
    async execute({filename, content}, {signal}) {
      if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,79}\.(html|svg|txt|md|csv|json)$/i.test(filename)) throw new Error('Invalid artifact name');
      if (!content || Buffer.byteLength(content) > 512 * 1024) throw new Error('Artifact content is empty or too large');
      signal.throwIfAborted();
      const file = await open(join(root, filename), constants.O_WRONLY | constants.O_CREAT | constants.O_TRUNC | constants.O_NOFOLLOW, 0o600);
      try { await file.writeFile(content, {encoding:'utf8', signal}); } finally { await file.close(); }
      return filename;
    },
  });
}
