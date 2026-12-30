import {
  createRootRoute,
  createRoute,
  createRouter,
  type RouterHistory,
  redirect,
} from "@tanstack/react-router";
import { Compare } from "./screens/Compare";
import { ControlRoom } from "./screens/ControlRoom";
import { Home } from "./screens/Home";
import { LayerStack } from "./screens/LayerStack";
import { SpeedLab } from "./screens/SpeedLab";
import { parseSearch, stringifySearch, validateSearch } from "./search";

const root = createRootRoute({ validateSearch });

const home = createRoute({
  getParentRoute: () => root,
  path: "/",
  // Links saved from before the start page point here, with a sentence or heads in them.
  beforeLoad: ({ search }) => {
    if (Object.keys(search).length > 0) throw redirect({ to: "/layers", search });
  },
  component: Home,
});

const layers = createRoute({
  getParentRoute: () => root,
  path: "/layers",
  component: LayerStack,
});

/** Addresses from earlier versions. Links that people saved keep working. */
const start = createRoute({
  getParentRoute: () => root,
  path: "/start",
  beforeLoad: ({ search }) => {
    throw redirect({ to: "/", search });
  },
});

const control = createRoute({
  getParentRoute: () => root,
  path: "/control",
  component: ControlRoom,
});

const compare = createRoute({ getParentRoute: () => root, path: "/compare", component: Compare });

const speed = createRoute({ getParentRoute: () => root, path: "/speed", component: SpeedLab });

export function makeRouter(history?: RouterHistory) {
  return createRouter({
    routeTree: root.addChildren([home, layers, control, compare, speed, start]),
    parseSearch,
    stringifySearch,
    history,
  });
}

declare module "@tanstack/react-router" {
  interface Register {
    router: ReturnType<typeof makeRouter>;
  }
}
