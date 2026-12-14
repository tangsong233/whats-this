// Adapted from the described Kota-Ohno/seethrough-live2d-pipeline workflow (MIT).
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { writePsdBuffer } from 'ag-psd';
import { PNG } from 'pngjs';

const modes = new Map(['normal', 'multiply', 'screen', 'linear_dodge', 'overlay']
  .map(mode => [mode, mode.replace('_', ' ')]));

function check(condition, message) {
  if (!condition) throw new Error(message);
}

function build() {
  const { values: { spec, out } } = parseArgs({
    options: { spec: { type: 'string' }, out: { type: 'string' } },
  });
  check(spec && out, 'usage: --spec <json> --out <psd>');
  const { canvas_width: width, canvas_height: height, preview_path, layers } =
    JSON.parse(readFileSync(spec, 'utf8'));
  check([width, height].every(n => Number.isInteger(n) && n > 0 && n <= 30000),
    'invalid PSD canvas dimensions');
  check(Array.isArray(layers) && layers.length, 'missing layers');
  function png(file) {
    check(typeof file === 'string' && file.trim(), 'missing PNG path');
    const image = PNG.sync.read(readFileSync(resolve(dirname(spec), file)));
    return { width: image.width, height: image.height, data: new Uint8ClampedArray(image.data) };
  }
  const imageData = png(preview_path);
  check(imageData.width === width && imageData.height === height, 'preview size mismatch');
  const children = [];
  for (const item of layers.sort((a, b) => a.z_index - b.z_index)) {
    const { name, left = 0, top = 0, opacity = 1, visible = true,
      blend_mode = 'normal', group, z_index } = item;
    check(typeof name === 'string' && name.trim(), 'invalid layer name');
    check([left, top, z_index].every(Number.isSafeInteger), name + ': invalid position or z_index');
    check(Number.isFinite(opacity) && opacity >= 0 && opacity <= 1 &&
      typeof visible === 'boolean' && modes.has(blend_mode), name + ': invalid layer settings');
    let branch = children;
    // Reopen discontinuous groups so interleaved z-order survives export.
    if (group != null) {
      check(typeof group === 'string', name + ': invalid group');
      for (const part of group.split('/')) {
        check(part.trim(), name + ': empty group segment');
        const last = branch.at(-1);
        if (!last?.children || last.name !== part) {
          branch.push({ name: part, opened: true, children: [], blendMode: 'pass through' });
        }
        branch = branch.at(-1).children;
      }
    }
    branch.push({ name, left, top, opacity, hidden: !visible,
      blendMode: modes.get(blend_mode), imageData: png(item.image_path) });
  }
  writeFileSync(out, writePsdBuffer({ width, height, children, imageData }));
}

try {
  build();
} catch (error) {
  console.error('build_psd:', error.message);
  process.exitCode = 1;
}
