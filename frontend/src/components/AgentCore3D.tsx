import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { AgentStat } from "../types/echomind";

export interface AgentCore3DProps {
  isThinking: boolean;
  primaryAgent?: string;
  supportingAgents?: string[];
  escalated?: boolean;
  intent?: string;
  agentStats: Record<string, AgentStat>;
  selectedAgent: string | null;
  onSelectAgent: (agentKey: string) => void;
}

interface NodeMeta {
  key: string;
  label: string;
  color: string;
  angle: number;
  radius: number;
  yOffset: number;
}

const AGENT_NODES: NodeMeta[] = [
  { key: "general", label: "导诊 General", color: "#38bdf8", angle: 0.0, radius: 4.2, yOffset: 0.9 },
  { key: "knowledge_qa", label: "答疑 QA", color: "#818cf8", angle: 0.9, radius: 4.35, yOffset: -0.45 },
  { key: "homework_tutor", label: "作业 Tutor", color: "#34d399", angle: 1.8, radius: 4.15, yOffset: 0.75 },
  { key: "study_plan", label: "计划 Plan", color: "#fbbf24", angle: 2.7, radius: 4.3, yOffset: -0.75 },
  { key: "exam_consult", label: "考纲 Exam", color: "#c084fc", angle: 3.6, radius: 4.1, yOffset: 0.65 },
  { key: "course_recommend", label: "选课 Course", color: "#2dd4bf", angle: 4.5, radius: 4.35, yOffset: -0.5 },
  { key: "escalation", label: "班主任 Handoff", color: "#fb7185", angle: 5.4, radius: 4.15, yOffset: 0.45 },
];

const BEAM_SEGMENTS = 28;

export function AgentCore3D({
  isThinking,
  primaryAgent,
  supportingAgents = [],
  escalated = false,
  intent,
  agentStats,
  selectedAgent,
  onSelectAgent,
}: AgentCore3DProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const hudRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const [webglUnavailable, setWebglUnavailable] = useState(false);

  const stateRef = useRef({
    isThinking,
    primaryAgent,
    supportingAgents,
    escalated,
    selectedAgent,
  });
  stateRef.current = {
    isThinking,
    primaryAgent,
    supportingAgents,
    escalated,
    selectedAgent,
  };

  const onSelectRef = useRef(onSelectAgent);
  onSelectRef.current = onSelectAgent;

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 540;
    const height = container.clientHeight || 420;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: "high-performance",
      });
    } catch {
      setWebglUnavailable(true);
      return;
    }

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
    camera.position.set(0, 1.8, 10.6);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.setClearColor(0x000000, 0);
    container.appendChild(renderer.domElement);

    // Lighting
    const ambient = new THREE.AmbientLight(0xbcd7ff, 0.9);
    scene.add(ambient);

    const keyLight = new THREE.PointLight(0x38bdf8, 4.2, 24);
    keyLight.position.set(4, 5, 6);
    scene.add(keyLight);

    const rimLight = new THREE.PointLight(0xc084fc, 3.6, 24);
    rimLight.position.set(-5, -3, 4);
    scene.add(rimLight);

    // Root pivot for drag rotation
    const rootGroup = new THREE.Group();
    scene.add(rootGroup);

    // Central crystalline core
    const outerCoreGeo = new THREE.IcosahedronGeometry(1.42, 1);
    const outerCoreMat = new THREE.MeshPhysicalMaterial({
      color: 0x38bdf8,
      emissive: 0x1d4ed8,
      emissiveIntensity: 0.55,
      wireframe: true,
      transparent: true,
      opacity: 0.75,
    });
    const outerCore = new THREE.Mesh(outerCoreGeo, outerCoreMat);
    rootGroup.add(outerCore);

    const innerCoreGeo = new THREE.OctahedronGeometry(0.86, 2);
    const innerCoreMat = new THREE.MeshStandardMaterial({
      color: 0x7dd3fc,
      emissive: 0x6366f1,
      emissiveIntensity: 1.25,
      roughness: 0.15,
      metalness: 0.7,
    });
    const innerCore = new THREE.Mesh(innerCoreGeo, innerCoreMat);
    rootGroup.add(innerCore);

    // Gyroscope rings
    const ringGeo1 = new THREE.TorusGeometry(2.1, 0.025, 16, 100);
    const ringMat1 = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.45,
    });
    const ring1 = new THREE.Mesh(ringGeo1, ringMat1);
    ring1.rotation.x = Math.PI * 0.35;
    rootGroup.add(ring1);

    const ringGeo2 = new THREE.TorusGeometry(2.55, 0.02, 16, 100);
    const ringMat2 = new THREE.MeshBasicMaterial({
      color: 0xc084fc,
      transparent: true,
      opacity: 0.32,
    });
    const ring2 = new THREE.Mesh(ringGeo2, ringMat2);
    ring2.rotation.y = Math.PI * 0.4;
    ring2.rotation.x = -Math.PI * 0.22;
    rootGroup.add(ring2);

    // Outer orbital ring
    const orbitTrackGeo = new THREE.TorusGeometry(4.15, 0.014, 12, 120);
    const orbitTrackMat = new THREE.MeshBasicMaterial({
      color: 0x64748b,
      transparent: true,
      opacity: 0.28,
    });
    const orbitTrack = new THREE.Mesh(orbitTrackGeo, orbitTrackMat);
    orbitTrack.rotation.x = Math.PI / 2;
    rootGroup.add(orbitTrack);

    // Core particle halo
    const haloCount = 260;
    const haloPos = new Float32Array(haloCount * 3);
    for (let i = 0; i < haloCount; i++) {
      const r = 1.8 + Math.random() * 3.4;
      const theta = Math.random() * Math.PI * 2;
      const phi = (Math.random() - 0.5) * Math.PI * 0.65;
      haloPos[i * 3] = r * Math.cos(theta) * Math.cos(phi);
      haloPos[i * 3 + 1] = r * Math.sin(phi);
      haloPos[i * 3 + 2] = r * Math.sin(theta) * Math.cos(phi);
    }
    const haloGeo = new THREE.BufferGeometry();
    haloGeo.setAttribute("position", new THREE.BufferAttribute(haloPos, 3));
    const haloMat = new THREE.PointsMaterial({
      color: 0x7dd3fc,
      size: 0.06,
      transparent: true,
      opacity: 0.65,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const haloPoints = new THREE.Points(haloGeo, haloMat);
    rootGroup.add(haloPoints);

    // Satellite nodes + neural beams + traveling packets
    const nodeObjects: Array<{
      meta: NodeMeta;
      group: THREE.Group;
      mesh: THREE.Mesh;
      halo: THREE.Mesh;
      beam: THREE.Line;
      packet: THREE.Mesh;
      beamCurve: THREE.QuadraticBezierCurve3;
      beamPositions: Float32Array;
      beamPosAttr: THREE.BufferAttribute;
    }> = [];

    const clickableMeshes: THREE.Mesh[] = [];
    // 7 个节点共享同一组基础几何体（21 -> 3 个几何体实例）
    const sharedSphereGeo = new THREE.SphereGeometry(0.42, 24, 24);
    const sharedHaloRingGeo = new THREE.RingGeometry(0.54, 0.62, 32);
    const sharedPacketGeo = new THREE.SphereGeometry(0.11, 12, 12);

    for (const meta of AGENT_NODES) {
      const group = new THREE.Group();
      const colorObj = new THREE.Color(meta.color);

      const sphereMat = new THREE.MeshStandardMaterial({
        color: colorObj,
        emissive: colorObj,
        emissiveIntensity: 0.6,
        roughness: 0.2,
        metalness: 0.55,
      });
      const mesh = new THREE.Mesh(sharedSphereGeo, sphereMat);
      mesh.userData = { agentKey: meta.key };
      clickableMeshes.push(mesh);
      group.add(mesh);

      const haloRingMat = new THREE.MeshBasicMaterial({
        color: colorObj,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.45,
      });
      const halo = new THREE.Mesh(sharedHaloRingGeo, haloRingMat);
      halo.rotation.x = Math.PI / 2;
      group.add(halo);

      rootGroup.add(group);

      // 预分配动态 GPU BufferAttribute，后续每帧就地更新避免 420 次/秒重建 Buffer
      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, 1.0, 0),
        new THREE.Vector3(meta.radius, 0, 0)
      );
      const beamPositions = new Float32Array((BEAM_SEGMENTS + 1) * 3);
      const beamPosAttr = new THREE.BufferAttribute(beamPositions, 3);
      beamPosAttr.setUsage(THREE.DynamicDrawUsage);
      const beamGeo = new THREE.BufferGeometry();
      beamGeo.setAttribute("position", beamPosAttr);

      const beamMat = new THREE.LineBasicMaterial({
        color: colorObj,
        transparent: true,
        opacity: 0.22,
      });
      const beam = new THREE.Line(beamGeo, beamMat);
      rootGroup.add(beam);

      const packetMat = new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0,
      });
      const packet = new THREE.Mesh(sharedPacketGeo, packetMat);
      rootGroup.add(packet);

      nodeObjects.push({
        meta,
        group,
        mesh,
        halo,
        beam,
        packet,
        beamCurve: curve,
        beamPositions,
        beamPosAttr,
      });
    }

    // Drag-to-orbit + click raycast
    let isDragging = false;
    let dragMoved = false;
    let lastX = 0;
    let lastY = 0;
    let targetRotY = 0.2;
    let targetRotX = 0.12;
    let zoom = 10.6;

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    const onPointerDown = (e: PointerEvent) => {
      isDragging = true;
      dragMoved = false;
      lastX = e.clientX;
      lastY = e.clientY;
    };

    const onPointerMove = (e: PointerEvent) => {
      if (!isDragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
        dragMoved = true;
      }
      targetRotY += dx * 0.008;
      targetRotX = Math.max(-0.55, Math.min(0.65, targetRotX + dy * 0.006));
      lastX = e.clientX;
      lastY = e.clientY;
    };

    const onPointerUp = (e: PointerEvent) => {
      if (!isDragging) return;
      isDragging = false;
      if (!dragMoved) {
        const rect = renderer.domElement.getBoundingClientRect();
        pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointer, camera);
        const hits = raycaster.intersectObjects(clickableMeshes, false);
        if (hits.length > 0) {
          const hitKey = hits[0].object.userData?.agentKey;
          if (hitKey) {
            onSelectRef.current(hitKey);
          }
        }
      }
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      zoom = Math.max(7.2, Math.min(14.5, zoom + e.deltaY * 0.006));
    };

    const dom = renderer.domElement;
    dom.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    dom.addEventListener("wheel", onWheel, { passive: false });

    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth || 540;
      const h = container.clientHeight || 420;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let rafId = 0;
    let contextLost = false;
    const clock = new THREE.Clock();
    const tmpVec = new THREE.Vector3();
    const scratchScaleVec = new THREE.Vector3();
    const scratchCurvePt = new THREE.Vector3();

    const animate = () => {
      if (document.hidden || contextLost) {
        rafId = 0;
        return;
      }
      const t = clock.getElapsedTime();
      const {
        isThinking: thinking,
        primaryAgent: primary,
        supportingAgents: supporting,
        escalated: isEscalated,
        selectedAgent: selected,
      } = stateRef.current;

      const spinSpeed = thinking ? 2.2 : 0.45;
      outerCore.rotation.y += 0.007 * spinSpeed;
      outerCore.rotation.x += 0.004 * spinSpeed;
      innerCore.rotation.y -= 0.012 * spinSpeed;
      innerCore.rotation.z += 0.006 * spinSpeed;

      const pulseScale = thinking
        ? 1 + Math.sin(t * 7.5) * 0.09
        : 1 + Math.sin(t * 2.2) * 0.035;
      outerCore.scale.setScalar(pulseScale);

      if (isEscalated) {
        outerCoreMat.color.setHex(0xfb7185);
        innerCoreMat.emissive.setHex(0xe11d48);
      } else if (thinking) {
        outerCoreMat.color.setHex(0x67e8f9);
        innerCoreMat.emissive.setHex(0x818cf8);
      } else {
        outerCoreMat.color.setHex(0x38bdf8);
        innerCoreMat.emissive.setHex(0x4f46e5);
      }

      ring1.rotation.z = t * (thinking ? 1.4 : 0.35);
      ring2.rotation.z = -t * (thinking ? 1.1 : 0.28);
      haloPoints.rotation.y = t * 0.14;

      if (!isDragging) {
        targetRotY += 0.0018;
      }
      rootGroup.rotation.y += (targetRotY - rootGroup.rotation.y) * 0.08;
      rootGroup.rotation.x += (targetRotX - rootGroup.rotation.x) * 0.08;
      camera.position.z += (zoom - camera.position.z) * 0.08;
      camera.lookAt(0, 0, 0);

      const w = container.clientWidth || 540;
      const h = container.clientHeight || 420;

      for (let i = 0; i < nodeObjects.length; i++) {
        const node = nodeObjects[i];
        const a = node.meta.angle + t * 0.18;
        const x = Math.cos(a) * node.meta.radius;
        const z = Math.sin(a) * node.meta.radius;
        const y = node.meta.yOffset + Math.sin(t * 1.4 + i) * 0.25;

        node.group.position.set(x, y, z);
        node.halo.lookAt(camera.position);

        const isPrimary = primary === node.meta.key;
        const isSupport = supporting.includes(node.meta.key);
        const isSelected = selected === node.meta.key;

        const targetScale = isPrimary ? 1.38 : isSupport || isSelected ? 1.18 : 0.92;
        scratchScaleVec.setScalar(targetScale);
        node.mesh.scale.lerp(scratchScaleVec, 0.12);

        const mat = node.mesh.material as THREE.MeshStandardMaterial;
        mat.emissiveIntensity = isPrimary ? 1.55 : isSupport ? 1.1 : thinking ? 0.85 : 0.45;

        // 就地更新预分配顶点缓冲，0 对象分配
        node.beamCurve.v1.set(x * 0.5, y + 1.15, z * 0.5);
        node.beamCurve.v2.set(x, y, z);
        const posArr = node.beamPositions;
        for (let s = 0; s <= BEAM_SEGMENTS; s++) {
          node.beamCurve.getPoint(s / BEAM_SEGMENTS, scratchCurvePt);
          const offset = s * 3;
          posArr[offset] = scratchCurvePt.x;
          posArr[offset + 1] = scratchCurvePt.y;
          posArr[offset + 2] = scratchCurvePt.z;
        }
        node.beamPosAttr.needsUpdate = true;

        const beamMat = node.beam.material as THREE.LineBasicMaterial;
        beamMat.opacity = isPrimary ? 0.95 : isSupport ? 0.65 : thinking ? 0.48 : 0.16;

        const packetMat = node.packet.material as THREE.MeshBasicMaterial;
        if (isPrimary || isSupport || thinking) {
          const progress = (t * (isPrimary ? 1.35 : 0.9) + i * 0.25) % 1;
          node.beamCurve.getPoint(progress, scratchCurvePt);
          node.packet.position.copy(scratchCurvePt);
          packetMat.opacity = isPrimary ? 0.95 : 0.65;
          packetMat.color.set(
            isEscalated && node.meta.key === "escalation" ? "#fb7185" : node.meta.color
          );
        } else {
          packetMat.opacity = 0;
        }

        // 通过 DOM ref 直接更新 translate3d，彻底消除每秒 30 次 React 重渲染
        node.group.getWorldPosition(tmpVec);
        tmpVec.y += 0.65;
        tmpVec.project(camera);
        const hudEl = hudRefs.current[node.meta.key];
        if (hudEl) {
          const visible = tmpVec.z > -1 && tmpVec.z < 1;
          if (visible) {
            const screenX = (tmpVec.x * 0.5 + 0.5) * w;
            const screenY = (-tmpVec.y * 0.5 + 0.5) * h;
            hudEl.style.transform = `translate3d(${screenX.toFixed(1)}px, ${screenY.toFixed(1)}px, 0) translate(-50%, -50%)`;
            hudEl.style.opacity = "1";
          } else {
            hudEl.style.opacity = "0";
          }
        }
      }

      renderer.render(scene, camera);
      rafId = requestAnimationFrame(animate);
    };

    const startLoop = () => {
      if (!rafId && !document.hidden && !contextLost) {
        clock.getDelta();
        rafId = requestAnimationFrame(animate);
      }
    };

    const onVisibilityChange = () => {
      if (document.hidden) {
        if (rafId) {
          cancelAnimationFrame(rafId);
          rafId = 0;
        }
      } else {
        startLoop();
      }
    };
    document.addEventListener("visibilitychange", onVisibilityChange);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      contextLost = true;
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };
    const onContextRestored = () => {
      contextLost = false;
      startLoop();
    };
    dom.addEventListener("webglcontextlost", onContextLost);
    dom.addEventListener("webglcontextrestored", onContextRestored);

    startLoop();

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      dom.removeEventListener("webglcontextlost", onContextLost);
      dom.removeEventListener("webglcontextrestored", onContextRestored);
      resizeObserver.disconnect();
      dom.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      dom.removeEventListener("wheel", onWheel);

      outerCoreGeo.dispose();
      outerCoreMat.dispose();
      innerCoreGeo.dispose();
      innerCoreMat.dispose();
      ringGeo1.dispose();
      ringMat1.dispose();
      ringGeo2.dispose();
      ringMat2.dispose();
      orbitTrackGeo.dispose();
      orbitTrackMat.dispose();
      haloGeo.dispose();
      haloMat.dispose();
      sharedSphereGeo.dispose();
      sharedHaloRingGeo.dispose();
      sharedPacketGeo.dispose();
      nodeObjects.forEach((n) => {
        (n.mesh.material as THREE.Material).dispose();
        (n.halo.material as THREE.Material).dispose();
        n.beam.geometry.dispose();
        (n.beam.material as THREE.Material).dispose();
        (n.packet.material as THREE.Material).dispose();
      });
      renderer.dispose();
      if (dom.parentNode === container) {
        container.removeChild(dom);
      }
    };
  }, []);

  const findStat = (agentKey: string): AgentStat | undefined => {
    const exact = agentStats[`${agentKey}_0`];
    if (exact) return exact;
    const foundKey = Object.keys(agentStats).find((k) => k.startsWith(agentKey));
    return foundKey ? agentStats[foundKey] : undefined;
  };

  if (webglUnavailable) {
    return (
      <div
        className="glass-subcard"
        style={{
          padding: 18,
          minHeight: 240,
          display: "flex",
          flexDirection: "column",
          gap: 12,
        }}
      >
        <div className="badge badge-amber" style={{ alignSelf: "flex-start" }}>
          当前环境未启用 WebGL · 已自动降级为 2D 节点视图
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(145px, 1fr))", gap: 8 }}>
          {AGENT_NODES.map((node) => {
            const stat = findStat(node.key);
            const active =
              primaryAgent === node.key ||
              supportingAgents.includes(node.key) ||
              selectedAgent === node.key;
            return (
              <button
                key={node.key}
                type="button"
                className="btn-ghost"
                style={{
                  justifyContent: "space-between",
                  padding: "8px 10px",
                  borderColor: active ? node.color : undefined,
                  background: active ? "rgba(56,189,248,0.14)" : undefined,
                }}
                onClick={() => onSelectAgent(node.key)}
              >
                <span>{node.label}</span>
                {stat && (
                  <span className="font-mono" style={{ fontSize: 11, color: "#94a3b8" }}>
                    {(stat.routing_score * 100).toFixed(0)}分
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </div>
    );
  }

  return (
    <div
      style={{
        position: "relative",
        width: "100%",
        height: "430px",
        borderRadius: "16px",
        overflow: "hidden",
        background:
          "radial-gradient(circle at 50% 48%, rgba(56, 189, 248, 0.11), rgba(15, 23, 48, 0.45) 62%, rgba(5, 8, 20, 0.85) 100%)",
        border: "1px solid rgba(56, 189, 248, 0.22)",
        cursor: "grab",
      }}
    >
      <div ref={mountRef} style={{ width: "100%", height: "100%" }} />

      {/* Projected 3D Agent HUD Tags (static DOM nodes moved via translate3d ref) */}
      {AGENT_NODES.map((meta) => {
        const isPrimary = primaryAgent === meta.key;
        const isSupport = supportingAgents.includes(meta.key);
        const isSelected = selectedAgent === meta.key;
        const stat = findStat(meta.key);
        return (
          <div
            key={meta.key}
            ref={(el) => {
              hudRefs.current[meta.key] = el;
            }}
            className={`hud-node-tag ${isPrimary || isSupport || isSelected ? "active" : ""} ${
              escalated && meta.key === "escalation" ? "escalated" : ""
            }`}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span
                style={{
                  width: 7,
                  height: 7,
                  borderRadius: "50%",
                  background: meta.color,
                  boxShadow: `0 0 8px ${meta.color}`,
                }}
              />
              <span style={{ fontWeight: 600, color: "#f8fafc" }}>{meta.label}</span>
              {isPrimary && <span className="badge badge-cyan">主路由</span>}
              {isSupport && <span className="badge badge-indigo">协同</span>}
              {stat && (
                <span className="font-mono" style={{ color: "#94a3b8", fontSize: 10.5 }}>
                  {(stat.routing_score * 100).toFixed(0)}分
                </span>
              )}
            </div>
          </div>
        );
      })}

      {/* Overlay Status Header */}
      <div
        style={{
          position: "absolute",
          top: 12,
          left: 14,
          right: 14,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          pointerEvents: "none",
          gap: 8,
          flexWrap: "wrap",
        }}
      >
        <div className="badge badge-cyan" style={{ backdropFilter: "blur(8px)" }}>
          3D 神经路由拓扑 · {isThinking ? "推理路由中..." : primaryAgent ? `当前激活: ${primaryAgent}` : "待命中"}
        </div>
        {intent && (
          <div className="badge badge-violet font-mono" style={{ backdropFilter: "blur(8px)" }}>
            intent: {intent}
          </div>
        )}
      </div>

      {/* Bottom Interactive Hint */}
      <div
        style={{
          position: "absolute",
          bottom: 10,
          left: 14,
          right: 14,
          display: "flex",
          justifyContent: "space-between",
          fontSize: 11,
          color: "rgba(159, 178, 217, 0.78)",
          pointerEvents: "none",
        }}
      >
        <span>拖拽旋转视角 · 滚轮缩放 · 点击 3D 节点查看 Agent 契约</span>
        <span className="font-mono">WebGL · Three.js</span>
      </div>
    </div>
  );
}
