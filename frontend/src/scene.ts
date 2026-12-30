import * as T from "three";

/** What the picture needs to know. Colours are the ones the labels use too. */
export interface Plan {
  words: number;
  stops: { reads?: number; colour: string; was: number; now: number }[];
  answer: string;
}

export interface View {
  /** Degrees around the factory, and degrees above the floor. */
  turn: number;
  tilt: number;
}

export const VIEW: View = { turn: 9, tilt: 15 };

const PITCH = 3.35;
const ROW = 16;
const GLASS = { radius: 0.52, height: 2.1 };
const SHELF = { width: 20.2, up: 5.6, back: -2.6, gap: 0.95 };

type Spot = [x: number, y: number, z: number];

/** Where everything stands. The labels hang on these spots. */
export function spots(words: number, stops: number) {
  const rows = Math.ceil(words / ROW);
  const inRow = Math.ceil(words / rows);
  const cell = Math.min(2.3, SHELF.width / inRow);
  return {
    cell,
    rows,
    words: Array.from({ length: words }, (_, i): Spot => {
      const row = Math.floor(i / inRow);
      const here = row === rows - 1 ? words - row * inRow : inRow;
      // A short last row starts under the first word, as in a book.
      const start = rows > 1 ? inRow : here;
      return [
        ((i % inRow) - (start - 1) / 2) * cell,
        SHELF.up + (rows - 1 - row) * SHELF.gap,
        SHELF.back,
      ];
    }),
    machines: Array.from({ length: stops }, (_, i): Spot => {
      return [(i - (stops - 1) / 2) * PITCH - 0.75, 0, 0];
    }),
    glasses: Array.from({ length: stops }, (_, i): Spot => {
      return [(i - (stops - 1) / 2) * PITCH + 0.92, 0, 0];
    }),
  };
}

const ease = (from: number, to: number, x: number) => {
  const t = Math.max(0, Math.min(1, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
};

/** How far machine `i` is when the line stands at `at`. Each part starts before the last one ends. */
export function progress(at: number, i: number) {
  const x = at - i;
  return { pipe: ease(0, 0.45, x), lamp: ease(0.35, 0.55, x), glass: ease(0.5, 0.95, x) };
}

export interface Frame {
  /** Where the line stands: 0 is before the first machine, 1.5 is halfway through the second. */
  at: number;
  /** From a place in the factory to a place on screen, in pixels. */
  project: (spot: Spot) => [x: number, y: number];
  /** A place along the pipe of machine `i`: 0 is at the word, 1 is at the machine. */
  along: (i: number, t: number) => [x: number, y: number];
  /** Pixels in one unit, about where the machines stand. */
  unit: number;
}

export interface Factory {
  go: (step: number, calm: boolean) => void;
  look: (view: View) => void;
  size: (width: number, height: number) => void;
  /** The machine at this place on screen, counted from 0. */
  pick: (x: number, y: number) => number | undefined;
  stop: () => void;
}

/** Builds the factory. Throws if the browser cannot draw in 3D. */
export function build(
  canvas: HTMLCanvasElement,
  plan: Plan,
  draw: (frame: Frame) => void,
  start = 0,
) {
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(30, 2, 0.5, 200);
  const place = spots(plan.words, plan.stops.length);
  const wide = plan.stops.length * PITCH;

  scene.add(new T.HemisphereLight(0xaebfe6, 0x10131b, 1.5));
  const sun = new T.DirectionalLight(0xffffff, 2.2);
  sun.position.set(-7, 14, 10);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -15, right: 15, top: 12, bottom: -12 });
  scene.add(sun);

  const paint = (colour: T.ColorRepresentation) =>
    new T.MeshStandardMaterial({ color: colour, roughness: 0.55, metalness: 0.1 });
  const box = (size: Spot, at: Spot, material: T.Material) => {
    const mesh = new T.Mesh(new T.BoxGeometry(...size), material);
    mesh.position.set(...at);
    mesh.castShadow = mesh.receiveShadow = true;
    scene.add(mesh);
    return mesh;
  };
  const halo = haze();
  const glow = (colour: T.ColorRepresentation, size: number, opacity: number) => {
    const sprite = new T.Sprite(
      new T.SpriteMaterial({
        map: halo,
        color: colour,
        opacity,
        transparent: true,
        blending: T.AdditiveBlending,
        depthWrite: false,
      }),
    );
    sprite.scale.setScalar(size);
    scene.add(sprite);
    return sprite;
  };

  // The floor, the belt and the shelf that the sentence stands on.
  box([wide + 3, 0.3, 7], [0, -0.95, 0.3], paint(0x11151e));
  box([wide + 0.7, 0.22, 1.5], [0, -0.1, 0], paint(0x2b3344));
  box([wide + 0.7, 0.5, 1.2], [0, -0.5, 0], paint(0x1a202c));
  const slat = paint(0x46516a);
  const slats: T.Mesh[] = [];
  for (let x = -wide / 2; x <= wide / 2; x += 0.5)
    slats.push(box([0.05, 0.03, 1.5], [x, 0.02, 0], slat));
  // What the sentence has picked up so far rides the belt into the next machine.
  const cargo = glow(0xffffff, 1.1, 0);
  for (let row = 0; row < place.rows; row++) {
    const y = SHELF.up - 0.42 + row * SHELF.gap;
    const long = place.cell * Math.ceil(plan.words / place.rows) + 0.2;
    box([long, 0.1, 0.5], [0, y, SHELF.back], paint(0x343e52)).castShadow = false;
  }

  const dark = new T.Color(0x2b3344);
  const machines = plan.stops.map((stop, i) => {
    const [x] = place.machines[i];
    const [gx] = place.glasses[i];
    const colour = new T.Color(stop.colour);
    const body = [
      box([1.55, 1.9, 2], [x, 0.95, 0], paint(0x44516e)),
      box([1.7, 0.16, 2.15], [x, 1.95, 0], paint(0x5d6c8d)),
    ];
    const lamp = new T.Mesh(
      new T.CircleGeometry(0.36, 40),
      new T.MeshBasicMaterial({ color: dark }),
    );
    lamp.position.set(x, 1.15, 1.011);
    scene.add(lamp);
    const shine = glow(colour, 1.7, 0);
    shine.position.set(x, 1.15, 1.1);

    let pipe:
      | { full: T.Mesh; count: number; path: T.Curve<T.Vector3>; dots: T.Sprite[] }
      | undefined;
    if (stop.reads !== undefined) {
      const [fx, fy, fz] = place.words[stop.reads];
      const low = SHELF.up - 1.1;
      const path = new T.CatmullRomCurve3([
        new T.Vector3(fx, fy - 0.45, fz - (fy > SHELF.up ? 0.3 : 0)),
        new T.Vector3(fx, low, fz + 0.3),
        new T.Vector3(fx * 0.35 + x * 0.65, 3.6, -1),
        new T.Vector3(x, 2.8, 0),
        new T.Vector3(x, 2, 0),
      ]);
      const tube = new T.TubeGeometry(path, 100, 0.085, 10);
      const empty = new T.MeshBasicMaterial({ color: 0x5a6886, transparent: true, opacity: 0.22 });
      empty.depthWrite = false;
      scene.add(new T.Mesh(tube, empty));
      const inner = new T.TubeGeometry(path, 100, 0.09, 10);
      const full = new T.Mesh(inner, new T.MeshBasicMaterial({ color: colour }));
      scene.add(full);
      pipe = {
        full,
        count: inner.index?.count ?? 0,
        path,
        dots: Array.from({ length: 6 }, () => glow(0xffffff, 0.36, 0)),
      };
    }

    const { radius, height } = GLASS;
    const glass = new T.Mesh(
      new T.CylinderGeometry(radius, radius, height, 40, 1, true),
      new T.MeshStandardMaterial({
        color: 0xbcd0ff,
        transparent: true,
        opacity: 0.2,
        side: T.DoubleSide,
        depthWrite: false,
      }),
    );
    glass.position.set(gx, height / 2 + 0.02, 0);
    scene.add(glass);
    for (const y of [0.02, height + 0.02]) {
      const rim = new T.Mesh(
        new T.TorusGeometry(radius, 0.03, 10, 50),
        new T.MeshBasicMaterial({ color: 0xaabada }),
      );
      rim.rotation.x = Math.PI / 2;
      rim.position.set(gx, y, 0);
      scene.add(rim);
    }
    const level = new T.Mesh(
      new T.CylinderGeometry(radius - 0.05, radius - 0.05, 1, 40),
      new T.MeshBasicMaterial({ color: plan.answer }),
    );
    scene.add(level);
    const warm = glow(plan.answer, 2, 0);
    for (const mesh of [...body, lamp, glass]) mesh.userData.stop = i;
    return {
      stop,
      colour,
      body,
      lamp,
      shine,
      pipe,
      level,
      warm,
      x,
      gx,
      touch: [...body, lamp, glass],
    };
  });

  // The camera backs off until all of this is in the picture.
  const top = place.words[0];
  const reach = (place.cell * Math.ceil(plan.words / place.rows)) / 2;
  const edges = [-1, 1].flatMap((side) => [
    new T.Vector3(side * Math.max(reach, wide / 2 + 0.4), top[1] + 0.45, SHELF.back),
    new T.Vector3((side * wide) / 2 + side * 0.4, -1, 2.6),
    new T.Vector3((side * wide) / 2 + side * 0.4, 3, 0),
  ]);
  let view = VIEW;
  let [width, height] = [1300, 600];
  const aim = () => {
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    const [a, b] = [(view.turn * Math.PI) / 180, (view.tilt * Math.PI) / 180];
    const away = new T.Vector3(Math.sin(a) * Math.cos(b), Math.sin(b), Math.cos(a) * Math.cos(b));
    const target = new T.Vector3(0, 2, 0);
    let far = 25;
    for (let round = 0; round < 8; round++) {
      camera.position.copy(target).addScaledVector(away, far);
      camera.lookAt(target);
      camera.updateMatrixWorld();
      const seen = edges.map((edge) => edge.clone().project(camera));
      const [xs, ys] = [seen.map((p) => p.x), seen.map((p) => p.y)];
      const [left, right] = [Math.min(...xs), Math.max(...xs)];
      const [low, high] = [Math.min(...ys), Math.max(...ys)];
      const half = Math.tan((camera.fov * Math.PI) / 360) * far;
      const matrix = camera.matrixWorld.elements;
      target.addScaledVector(
        new T.Vector3(matrix[0], matrix[1], matrix[2]),
        ((left + right) / 2) * half * camera.aspect,
      );
      target.addScaledVector(
        new T.Vector3(matrix[4], matrix[5], matrix[6]),
        ((low + high) / 2) * half,
      );
      far *= Math.max((right - left) / 1.9, (high - low) / 1.84);
    }
  };

  let at = start;
  let goal = start;
  let still = true;
  let frame = 0;
  let before = 0;
  /** The dots in the pipes rest after a while, so that an open tab costs nothing. */
  let awake = 0;

  const project = ([x, y, z]: Spot): [number, number] => {
    const p = new T.Vector3(x, y, z).project(camera);
    return [((p.x + 1) / 2) * width, ((1 - p.y) / 2) * height];
  };

  const paintFrame = (now: number) => {
    cargo.material.opacity = 0;
    machines.forEach(({ stop, colour, body, lamp, shine, pipe, level, warm, x, gx }, i) => {
      const { pipe: run, lamp: lit, glass } = progress(at, i);
      lamp.material.color.copy(dark).lerp(colour, lit);
      // The machine shakes while it works.
      const work = Math.max(0, Math.min(1, (at - i - 0.35) / 0.5));
      const shake = Math.sin(work * Math.PI) * Math.sin(work * Math.PI * 6) * 0.07;
      body[0].scale.set(1 - shake / 2, 1 + shake, 1 - shake / 2);
      body[0].position.y = 0.95 * (1 + shake);
      body[1].position.y = 1.95 + 1.9 * shake;
      lamp.scale.setScalar(1 + Math.abs(shake) * 3);
      if (run > 0 && run < 1) {
        const from = i === 0 ? -wide / 2 - 0.3 : machines[i - 1].gx;
        cargo.position.set(from + (x - from) * run, 0.45, 0.9);
        cargo.material.opacity = 0.9;
      }
      shine.material.opacity = 0.5 * lit;
      if (pipe) {
        pipe.full.visible = run > 0;
        pipe.full.geometry.setDrawRange(0, Math.round(run * 100) * (pipe.count / 100));
        pipe.dots.forEach((dot, k) => {
          const along = still ? (k + 0.5) / 6 : (k / 6 + now / 2600) % 1;
          dot.material.opacity = along < run ? 0.75 : 0;
          dot.position.copy(pipe.path.getPoint(along));
        });
      }
      const p = stop.was + (stop.now - stop.was) * glass;
      const tall = GLASS.height * p;
      level.visible = progress(at, i).lamp > 0.5 && p > 0.004;
      level.scale.y = Math.max(0.001, tall);
      level.position.set(gx, tall / 2 + 0.03, 0);
      warm.position.set(gx, tall / 2, 0.6);
      warm.scale.setScalar(1 + 2.6 * p);
      warm.material.opacity = level.visible ? 0.35 : 0;
    });
    if (at !== goal)
      slats.forEach((mesh, k) => {
        mesh.position.x = -wide / 2 + ((k * 0.5 + now / 700) % (wide + 0.5));
      });
    renderer.render(scene, camera);
    const [left] = project([0, 0, 0]);
    const [right] = project([1, 0, 0]);
    const [x1, y1] = project([0, 1, 0]);
    const [x0, y0] = project([0, 0, 0]);
    const along = (i: number, t: number): [number, number] => {
      const path = machines[i]?.pipe?.path;
      return path ? project(path.getPoint(t).toArray()) : [0, 0];
    };
    draw({ at, project, along, unit: Math.max(right - left, Math.hypot(x1 - x0, y1 - y0)) });
  };

  const tick = (now: number) => {
    const passed = Math.min(0.1, (now - before) / 1000);
    before = now;
    const gap = goal - at;
    // One machine takes about two seconds, at an even speed. A longer way is taken in a hurry.
    const pace = (Math.abs(gap) > 1.01 ? Math.abs(gap) * 1.5 : 0.55) * passed;
    at = still || Math.abs(gap) <= pace ? goal : at + Math.sign(gap) * pace;
    paintFrame(now);
    frame = !still && (at !== goal || now < awake) ? requestAnimationFrame(tick) : 0;
  };
  const wake = () => {
    awake = performance.now() + 12000;
    if (frame) return;
    before = performance.now();
    frame = requestAnimationFrame(tick);
  };

  const beam = new T.Raycaster();
  const touch = machines.flatMap((machine) => machine.touch);
  return {
    go(step, calm) {
      goal = step;
      still = calm;
      // Starting over does not run the line backwards.
      if (step === 0) at = 0;
      wake();
    },
    look(next) {
      view = next;
      aim();
      wake();
    },
    size(w, h) {
      [width, height] = [w, h];
      renderer.setSize(w, h, false);
      aim();
      wake();
    },
    pick(x, y) {
      beam.setFromCamera(new T.Vector2((x / width) * 2 - 1, 1 - (y / height) * 2), camera);
      return beam.intersectObjects(touch, false)[0]?.object.userData.stop;
    },
    stop() {
      cancelAnimationFrame(frame);
      scene.traverse((item) => {
        if (item instanceof T.Mesh || item instanceof T.Sprite) {
          item.geometry.dispose();
          item.material.dispose();
        }
      });
      halo.dispose();
      sun.dispose();
      renderer.dispose();
    },
  } satisfies Factory;
}

/** A soft round spot of light. */
function haze() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const pen = canvas.getContext("2d");
  if (pen) {
    const light = pen.createRadialGradient(64, 64, 0, 64, 64, 64);
    light.addColorStop(0, "#fff");
    light.addColorStop(0.25, "rgba(255,255,255,0.45)");
    light.addColorStop(1, "rgba(255,255,255,0)");
    pen.fillStyle = light;
    pen.fillRect(0, 0, 128, 128);
  }
  return new T.CanvasTexture(canvas);
}
