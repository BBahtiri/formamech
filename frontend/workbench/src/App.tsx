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
import { GeometryPage } from "./pages/GeometryPage";

// The schema-form engine is the heaviest dependency; load it on demand.
const CapabilityView = lazy(() => import("./pages/CapabilityView"));
const JobDetail = lazy(() => import("./pages/JobDetail"));
const MaterialPage = lazy(() => import("./pages/MaterialPage").then((m) => ({ default: m.MaterialPage })));
const SurrogatePage = lazy(() => import("./pages/SurrogatePage").then((m) => ({ default: m.SurrogatePage })));
const DesignPage = lazy(() => import("./pages/DesignPage").then((m) => ({ default: m.DesignPage })));
const CertifyPage = lazy(() => import("./pages/CertifyPage").then((m) => ({ default: m.CertifyPage })));
const DeliverPage = lazy(() => import("./pages/DeliverPage").then((m) => ({ default: m.DeliverPage })));
const RoboticsPage = lazy(() => import("./pages/RoboticsPage").then((m) => ({ default: m.RoboticsPage })));
const ValidatePage = lazy(() => import("./pages/ValidatePage").then((m) => ({ default: m.ValidatePage })));
const BushingPage = lazy(() => import("./pages/BushingPage").then((m) => ({ default: m.BushingPage })));
const AnalysisPage = lazy(() => import("./pages/AnalysisPage").then((m) => ({ default: m.AnalysisPage })));

export function App() {
  return (
    <Suspense fallback={<Spinner />}>
      <Routes>
        <Route element={<Shell />}>
          <Route index element={<Home />} />
          <Route path="p/geometry" element={<GeometryPage />} />
          <Route path="p/analysis" element={<AnalysisPage />} />
          <Route path="p/design" element={<DesignPage />} />
          <Route path="p/certify" element={<CertifyPage />} />
          <Route path="p/deliver" element={<DeliverPage />} />
          <Route path="p/validate" element={<ValidatePage />} />
          <Route path="p/robotics" element={<RoboticsPage />} />
          <Route path="p/material" element={<MaterialPage />} />
          <Route path="p/surrogate" element={<SurrogatePage />} />
          <Route path="p/bushing" element={<BushingPage />} />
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
