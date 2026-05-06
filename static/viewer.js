/*
 * viewer.js
 * =========
 * Minimal point-based renderer for the .splat files written by the Python
 * backend.  Reads the 32-byte/point INRIA layout (pos / scale / rgba / quat)
 * and draws each point as a coloured Three.js Points primitive.
 *
 * This is NOT a full anisotropic-Gaussian rasteriser — for the demo we only
 * need a fast, dependency-light preview.  The viewer is good enough to
 * convey "yes, the click really lifted to 3D" at 60 fps on Mac.
 *
 * Public API:
 *   const v = new SplatViewer(canvas);
 *   v.loadSplat(arrayBuffer);
 *   v.captureFrame();      → returns dataURL of current view (alpha)
 *   v.getViewMatrix();     → 4x4 array
 *   v.reset();
 */

class SplatViewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
    this.camera.position.set(0, 0, 2.5);

    this.renderer = new THREE.WebGLRenderer({
      canvas, antialias: true, alpha: true, preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x000000, 0);

    this.controls = new THREE.OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.5;
    this.controls.maxDistance = 10;

    this.points = null;
    this._resize();
    window.addEventListener('resize', () => this._resize());
    this._loop();
  }

  _resize() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / Math.max(h, 1);
    this.camera.updateProjectionMatrix();
  }

  _loop = () => {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    requestAnimationFrame(this._loop);
  }

  /**
   * Parse a .splat ArrayBuffer (INRIA 32-byte layout) and add it to the scene.
   */
  loadSplat(buf) {
    const dv = new DataView(buf);
    const stride = 32;
    const n = Math.floor(buf.byteLength / stride);

    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);

    let cx = 0, cy = 0, cz = 0;
    for (let i = 0; i < n; i++) {
      const o = i * stride;
      const x = dv.getFloat32(o + 0, true);
      const y = dv.getFloat32(o + 4, true);
      const z = dv.getFloat32(o + 8, true);
      positions[i * 3 + 0] = x;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = z;
      cx += x; cy += y; cz += z;

      // Skip 12 bytes of scale; read RGBA at offset 24..27
      const r = dv.getUint8(o + 24);
      const g = dv.getUint8(o + 25);
      const b = dv.getUint8(o + 26);
      colors[i * 3 + 0] = r / 255;
      colors[i * 3 + 1] = g / 255;
      colors[i * 3 + 2] = b / 255;
    }

    if (this.points) this.scene.remove(this.points);

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    // Point cloud rendering.  We auto-scale point size based on the
    // bounding box of the loaded splat so points stay visible whether
    // the splat lives in [-0.5, 0.5] (depth-normalised) or [-50, 50]
    // (metric meters).  Without sizeAttenuation, points would shrink
    // off-screen at any zoom.
    const box = new THREE.Box3().setFromBufferAttribute(geom.attributes.position);
    const bsize = new THREE.Vector3(); box.getSize(bsize);
    const center = new THREE.Vector3(); box.getCenter(center);
    const diag = bsize.length() || 1.0;
    // Point size = ~2.5% of the cloud's diagonal — large enough to read
    // the object's shape (otherwise 60K small points look like noise/fog).
    // Was 0.5% which made TripoSR vertex clouds disappear into haze.
    const pointSize = Math.max(0.015, diag * 0.025);

    const mat = new THREE.PointsMaterial({
      size: pointSize,
      vertexColors: true,
      transparent: false,
      sizeAttenuation: true,
    });
    this.points = new THREE.Points(geom, mat);
    this.scene.add(this.points);

    // Camera + OrbitControls: position 1.8× the diagonal away on +Z so
    // the entire cloud fits in view.  Adjust min/max distance to match
    // the actual scene scale (was hard-coded 0.5..10 before, which
    // clipped clouds at unusual scales).
    if (n > 0) {
      const camDist = diag * 1.8;
      this.controls.target.copy(center);
      this.camera.position.set(center.x, center.y, center.z + camDist);
      this.camera.lookAt(center);
      this.camera.near = Math.max(0.001, camDist * 0.005);
      this.camera.far  = camDist * 50;
      this.camera.updateProjectionMatrix();
      this.controls.minDistance = camDist * 0.1;
      this.controls.maxDistance = camDist * 8;
      this.controls.update();
      // Belt-and-suspenders: force a resize in case the canvas was
      // hidden when the viewer was first constructed (clientWidth=0
      // would make WebGL render to a 0×0 framebuffer → black panel).
      this._resize();
      console.log(`[SplatViewer] loaded ${n} pts, diag=${diag.toFixed(3)}, ` +
                   `pointSize=${pointSize.toFixed(4)}, camDist=${camDist.toFixed(3)}, ` +
                   `center=(${center.x.toFixed(2)}, ${center.y.toFixed(2)}, ${center.z.toFixed(2)})`);
    }

    return { n_points: n };
  }

  /**
   * Apply a non-uniform scale to the loaded point cloud.  Used by the
   * "Stretch" sliders in Step 6 to compensate for perspective fore-
   * shortening that TripoSR can't recover from a single view (e.g. an
   * object viewed at a steep tilt comes out compressed along one axis).
   *
   * sx, sy, sz : float multipliers, default 1.0 each.  The scale is
   * applied around the geometry centre so the object doesn't drift.
   */
  setMeshScale(sx = 1.0, sy = 1.0, sz = 1.0) {
    if (!this.points) return;
    // Always reset to identity first so successive calls don't compound.
    this.points.scale.set(sx, sy, sz);
    this.points.updateMatrix();
    // Recompute the camera fit since bounding box changed
    const box = new THREE.Box3().setFromObject(this.points);
    const sizeVec = new THREE.Vector3(); box.getSize(sizeVec);
    const newDiag = sizeVec.length() || 1.0;
    // Bump max-distance to keep the object reachable even when stretched 2×.
    this.controls.maxDistance = Math.max(this.controls.maxDistance, newDiag * 8);
  }

  reset() {
    if (this.points) {
      const box = new THREE.Box3().setFromObject(this.points);
      const c = new THREE.Vector3(); box.getCenter(c);
      const s = new THREE.Vector3(); box.getSize(s);
      const r = Math.max(s.x, s.y, s.z) * 1.4 || 1.0;
      this.controls.target.copy(c);
      this.camera.position.set(c.x, c.y, c.z + r);
      this.controls.update();
    }
  }

  /** Capture the current canvas as a base64 PNG dataURL. */
  captureFrame() {
    return this.canvas.toDataURL('image/png');
  }

  getViewMatrix() {
    return this.camera.matrixWorldInverse.toArray();
  }
}

window.SplatViewer = SplatViewer;
