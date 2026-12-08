import { Suspense, lazy } from "react";
import { Route, Routes } from "react-router-dom";
import { Spinner } from "./kit";
import { Shell } from "./shell/Shell";
import { AllCapabilities } from "./pages/AllCapabilities";
import { Home } from "./pages/Home";
import { Jobs } from "./pages/Jobs";
import { KitGallery } from "./pages/KitGallery";
import { PageView } from "./pages/PageView";
import { Preflight } from "./pages/Preflight";

// The schema-form engine is the heaviest dependency; load it on demand.
const CapabilityView = lazy(() => import("./pages/CapabilityView"));
const JobDetail = lazy(() => import("./pages/JobDetail"));

export function App() {
  return (
    <Suspense fallback={<Spinner />}>
      <Routes>
        <Route element={<Shell />}>
          <Route index element={<Home />} />
          <Route path="p/:pageId" element={<PageView />} />
          <Route path="c/:name" element={<CapabilityView />} />
          <Route path="all" element={<AllCapabilities />} />
          <Route path="jobs" element={<Jobs />} />
          <Route path="jobs/:jobId" element={<JobDetail />} />
          <Route path="preflight" element={<Preflight />} />
          <Route path="kit" element={<KitGallery />} />
          <Route path="*" element={<Home />} />
        </Route>
      </Routes>
    </Suspense>
  );
}
