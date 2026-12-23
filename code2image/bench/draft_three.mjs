// Three.js CPU renderer for headless nodes. Stream RGBA bytes to the common encoder.
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { once } from 'node:events';

const [worldFile, prefix] = process.argv.slice(2);
const require = createRequire(resolve(prefix, 'package.json'));
const THREE = await import(require.resolve('three').replace(/three\.cjs$/, 'three.module.js'));
const { SVGRenderer } = await import(require.resolve('three/addons/renderers/SVGRenderer.js'));
const { Resvg } = require('@resvg/resvg-js');
const world = JSON.parse(readFileSync(worldFile, 'utf8'));
const { width, height, K, view } = world;

// SVGRenderer uses a small DOM surface for its reusable pool of path elements.
globalThis.document = {
  createElementNS: () => ({
    style: {}, childNodes: [],
    setAttribute(k, v) { this[k] = v; },
    appendChild(node) { this.childNodes.push(node); },
    removeChild() { this.childNodes.shift(); }
  })
};
const renderer = new SVGRenderer();
renderer.setSize(width, height);
renderer.setPrecision(3);
const scene = new THREE.Scene();
const fov = 2 * Math.atan(height / (2 * K[1][1])) * 180 / Math.PI;
const camera = new THREE.PerspectiveCamera(fov, width / height, 0.001, 10);
const cvToGL = new THREE.Matrix4().makeScale(1, -1, -1);
camera.matrixAutoUpdate = false;
camera.matrix.set(...view.flat()).premultiply(cvToGL).invert();
camera.updateMatrixWorld(true);
const light = new THREE.DirectionalLight(0xfff5eb, 1.05);
light.position.set(-0.9, -0.24, 1);
scene.add(new THREE.AmbientLight(0xffffff, 0.42), light);

// SVGRenderer paints triangles by mean camera depth. Subdivide long faces so
// that a tilted box's far edge cannot set the ordering of its entire front.
const cell = Math.min(...world.objects.filter(o => o.shape !== 'plane').flatMap(o => o.size)) / 2;
function geometryFor(o) {
  switch (o.shape) {
    case 'plane': return new THREE.PlaneGeometry(o.size[0], o.size[1], 24, 12);
    case 'sphere': return new THREE.SphereGeometry(o.size[0] / 2, 16, 10);
    case 'box': {
      const divisions = o.size.map(s => Math.min(16, Math.ceil(s / cell)));
      return new THREE.BoxGeometry(...o.size, ...divisions);
    }
    default: throw new Error(`Unsupported Three.js primitive ${o.shape}`);
  }
}

for (const o of world.objects) {
  const color = new THREE.Color().setRGB(...o.color.map(c => c / 255), THREE.SRGBColorSpace);
  o.mesh = new THREE.Mesh(geometryFor(o), new THREE.MeshLambertMaterial({ color, flatShading: true }));
  // All moving objects are above the tabletop, even at contact.
  if (world.suite === 'complex' && o.shape === 'plane') o.mesh.renderOrder = -1;
  o.mesh.matrixAutoUpdate = false;
  scene.add(o.mesh);
}
for (let frame = 0; frame < world.frames; frame++) {
  for (const o of world.objects) {
    const [x, y, z] = o.positions[frame];
    const [a, b, c] = o.rotations[frame];
    o.mesh.matrix.set(...a, x, ...b, y, ...c, z, 0, 0, 0, 1);
    o.mesh.matrixWorldNeedsUpdate = true;
  }
  renderer.render(scene, camera);
  const svg = renderer.domElement;
  const paths = svg.childNodes.map(p => `<path d="${p.d}" style="${p.style}"/>`).join('');
  const frameSVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${svg.viewBox}"
                       width="${width}" height="${height}">${paths}</svg>`;
  const rgba = new Resvg(frameSVG, {background: '#c9c4ba'}).render().pixels;
  if (!process.stdout.write(rgba)) await once(process.stdout, 'drain');
}
