-- SPDX-License-Identifier: MIT-0
-- refrakt dataset capture for Garry's Mod (installed as addons/refrakt_capture/lua/autorun/).
-- Places playermodels (posed client-side models and client-side ragdolls) around random floor
-- points of the map, moves the camera (faces, busts, full bodies, groups) and hand-shakes every
-- shot with the host driver (tools/capture/gmod/gmod_drive.py) through files in data/refrakt/:
--   cfg.txt (JSON, host), models.txt (JSON list {mdl,item,split}, host), ack.txt (host: last shot
--   the recorder has captured), state.txt (Lua: "<k>" when shot k is on screen, "done" at the end),
--   shots.txt (Lua: one JSON line per shot: models, camera, probes for the depth check).
-- cfg.mode == "clip" (default "shots"): instead of single shots, smooth camera clips of 60-150
-- consecutive frames (ground-truth optical flow by reprojection, tools/capture/flow/gmod_flow_gt.py).
-- Camera and character animation are a pure function of the clip frame counter (FrameNumber()),
-- every frame of a clip is logged to poses.txt (one JSON line per rendered frame) and carries a
-- frame-number barcode in the top-left corner; clip_rec.txt ("1"/"0") gates the recorder
-- (REFRAKT_RECORD_TRIGGER); clips.txt gets one JSON line per clip; state.txt = "<k>" when clip k
-- has been recorded, the host acks with ack.txt = k.
AddCSLuaFile()

if SERVER then
  util.AddNetworkString("refrakt_pos")
  net.Receive("refrakt_pos", function(_, ply)
    local p = net.ReadVector()
    if IsValid(ply) then
      ply:SetMoveType(MOVETYPE_NOCLIP)
      ply:SetPos(p)
    end
  end)
  util.AddNetworkString("refrakt_seeds")
  net.Receive("refrakt_seeds", function(_, ply) -- map-wide spawn seeds: spawn points + nav area centres
    local pts = {}
    for _, cl in ipairs({"info_player_start", "info_player_deathmatch", "info_player_combine", "info_player_rebel",
      "info_player_terrorist", "info_player_counterterrorist", "info_player_teamspawn", "gmod_player_start",
      "info_player_axis", "info_player_allies", "info_player_red", "info_player_blue", "info_player_human",
      "info_player_zombie", "info_player_spawn", "info_player_coop"}) do
      for _, e in ipairs(ents.FindByClass(cl)) do pts[#pts + 1] = e:GetPos() end
    end
    local nav = 0
    if navmesh and navmesh.IsLoaded and navmesh.IsLoaded() then
      local areas = navmesh.GetAllNavAreas()
      nav = #areas
      for i = 1, math.min(#areas, 600) do
        local a = areas[math.random(#areas)]
        pts[#pts + 1] = a:GetRandomPoint()
      end
    end
    while #pts > 900 do table.remove(pts, math.random(#pts)) end
    net.Start("refrakt_seeds"); net.WriteUInt(nav, 16); net.WriteUInt(#pts, 16)
    for _, v in ipairs(pts) do net.WriteVector(v) end
    net.Send(ply)
  end)
  hook.Add("PlayerLoadout", "refrakt", function() return true end)
  hook.Add("PlayerSpawn", "refrakt", function(ply)
    timer.Simple(0, function()
      if not IsValid(ply) then return end
      ply:StripWeapons(); ply:SetNoDraw(true); ply:GodEnable(); ply:DrawShadow(false)
    end)
  end)
  return
end

local DIR = "refrakt/"
local cfg, models
local st = "boot"
local t0 = SysTime()
local floor = {}
local ents_ = {}
local view
local k = 0
local f0 = 0
local function frames() return FrameNumber() - f0 end
local tWait = 0
local cur = {}
local dl = nil
local bad = {}
local ok_ = {}
local tShot = 0
local sv_i = 0
local abPending = false
local dbg = {build_fail = 0, cam_fail = 0, spawned = 0, invalid = 0, tlast = 0}
-- several model rounds per map load (map loads dominate the cost): every round despawns, switches to
-- the next model set (models.txt "rset") and keeps camera spots away from the earlier ones of this load
local rnd_i, rshots, nsets = 1, 0, 1
local used = {} -- scene centres of this load
local spotR = 220 -- minimum distance to earlier centres (shrinks when the map runs out of room)
local seeds, navAreas, seedsIn = nil, 0, false
local mdlSeen, nMdl = {}, 0 -- distinct models this load (precache table)
local endReason = nil
local lumSeen, lumDark = 0, 0
local pendingKind, pendingTries = nil, 0 -- "studio" / "void": the last such scene failed, retry that kind -- map light at the characters (early end of night maps)
local cellsN, target = 0, 0
net.Receive("refrakt_seeds", function()
  navAreas = net.ReadUInt(16)
  local n = net.ReadUInt(16)
  seeds = {}
  for i = 1, n do seeds[i] = net.ReadVector() end
end)

-- natural standing / walking sequences only (no sitting without a chair, swimming, jumping, dancing, zombies)
local POSES = {"idle_all_01", "idle_all_02", "idle_passive", "idle_suitcase", "idle_magic", "idle_pistol",
  "idle_ar2", "idle_rpg", "idle_shotgun", "idle_melee", "idle_knife", "idle_fist", "idle_crossbow", "idle_dual",
  "idle_camera", "idle_grenade", "idle_slam", "walk_all", "menu_walk", "walk_suitcase", "pose_standing_01",
  "pose_standing_02", "pose_standing_03", "pose_standing_04", "idle_all_angry", "idle_all_scared", "taunt_cheer",
  "taunt_salute", "taunt_laugh", "menu_combine", "menu_gman", "seq_wave_smg1"}
-- lineups: upright, facing forward
local LINEUP_POSES = {"idle_all_01", "idle_all_02", "idle_passive", "pose_standing_01", "pose_standing_02",
  "pose_standing_03", "pose_standing_04", "idle_suitcase", "idle_all_angry", "idle_all_scared", "menu_gman",
  "menu_combine"}

local function rnd(a, b) return a + math.random() * (b - a) end
local function pick(t) return t[math.random(#t)] end
local function V(v) return {math.Round(v.x, 2), math.Round(v.y, 2), math.Round(v.z, 2)} end

local function writeState(s) file.Write(DIR .. "state.txt", s) end

-- ------------------------------------------------------------------ floor exploration
local function addFloor(p)
  for i = math.max(1, #floor - 300), #floor do
    if floor[i]:DistToSqr(p) < 48 * 48 then return end
  end
  floor[#floor + 1] = p
end

local function floorBelow(p)
  local d = util.TraceHull({start = p, endpos = p - Vector(0, 0, 700), mins = Vector(-12, -12, 0),
    maxs = Vector(12, 12, 8), mask = MASK_PLAYERSOLID, filter = LocalPlayer()})
  if not d.Hit or d.StartSolid or d.HitSky or d.HitNormal.z < 0.7 then return nil end
  local f = d.HitPos
  if bit.band(util.PointContents(f + Vector(0, 0, 6)), CONTENTS_WATER + CONTENTS_SLIME) ~= 0 then return nil end
  local up = util.TraceHull({start = f + Vector(0, 0, 2), endpos = f + Vector(0, 0, 80), mins = Vector(-14, -14, 0),
    maxs = Vector(14, 14, 4), mask = MASK_PLAYERSOLID, filter = LocalPlayer()})
  if up.Hit then return nil end
  return f
end

local function explore(n)
  for _ = 1, n do
    local base = pick(floor)
    local dir = Angle(0, rnd(-180, 180), 0):Forward()
    local s = base + Vector(0, 0, 40)
    local tr = util.TraceHull({start = s, endpos = s + dir * rnd(64, 1400), mins = Vector(-16, -16, 0),
      maxs = Vector(16, 16, 36), mask = MASK_PLAYERSOLID, filter = LocalPlayer()})
    if not tr.StartSolid then
      local e = tr.HitPos - dir * 20 + Vector(0, 0, rnd(0, 200))
      if not util.TraceLine({start = tr.HitPos - dir * 20, endpos = e, mask = MASK_PLAYERSOLID, filter = LocalPlayer()}).Hit then
        local f = floorBelow(e)
        if f then addFloor(f) end
      end
    end
  end
end

-- ------------------------------------------------------------------ scene
local hidden_ = {} -- map entities hidden for a studio shot
local propsOff = false -- static / detail props switched off for a studio shot (sv_cheats 1)
local function propsDraw(on)
  if propsOff == not on then return end
  RunConsoleCommand("r_drawstaticprops", on and "1" or "0")
  RunConsoleCommand("r_drawdetailprops", on and "1" or "0")
  propsOff = not on
end
local function clearScene()
  propsDraw(true)
  for _, e in ipairs(hidden_) do if IsValid(e) then e:SetNoDraw(false) end end
  hidden_ = {}
  for _, e in ipairs(ents_) do if IsValid(e) then e:Remove() end end
  ents_ = {}
  cur = {}
  dl = nil
end

local function poseModel(e, list)
  local seqs = {}
  for _, n in ipairs(list or POSES) do
    local s = e:LookupSequence(n)
    if s and s >= 0 then seqs[#seqs + 1] = {n, s} end
  end
  if #seqs == 0 then return nil end -- no standard animations: would stand in the bind (T) pose
  local name
  do
    local s = pick(seqs)
    name = s[1]
    e:ResetSequence(s[2])
    e:SetCycle(math.random())
    e:SetPlaybackRate(0)
  end
  for _, bg in ipairs(e:GetBodyGroups() or {}) do
    if bg.num > 1 and math.random() < 0.5 then e:SetBodygroup(bg.id, math.random(0, bg.num - 1)) end
  end
  if e:SkinCount() > 1 then e:SetSkin(math.random(0, e:SkinCount() - 1)) end
  return name
end

local B = "ValveBiped.Bip01_"

-- lift a model whose lowered feet went under the floor (lengthened legs)
local function fixFeet(c)
  if c.kind ~= "pose" or not c.bone or not IsValid(c.e) then return end
  local lo
  for _, n in ipairs({"L_Foot", "R_Foot", "L_Toe0", "R_Toe0"}) do
    local b = c.e:LookupBone(B .. n)
    local m = b and c.e:GetBoneMatrix(b)
    if m then lo = math.min(lo or 1e9, m:GetTranslation().z) end
  end
  local want = c.e:GetPos().z + 3 * (c.scale or 1)
  if lo and lo < want then
    c.e:SetPos(c.e:GetPos() + Vector(0, 0, want - lo))
    c.e:InvalidateBoneCache()
    c.e:SetupBones()
  end
end

-- ------------------------------------------------------------------ depth for non-opaque materials
-- Translucent ($translucent / $alpha<1 / ignorez) model materials are drawn without depth writes, so such
-- models (anime hair, skin-in-a-translucent-material models, ghost skins) are in the RGB but missing from
-- the depth buffer. Fix: after the normal draw, draw the same model again into depth only (colour writes
-- off) with an alpha-tested copy of each such material, so fully transparent texels still write nothing.
-- Additive materials (glows) stay depth-less: they are see-through by design.
local MV_ADDITIVE, MV_ALPHATEST, MV_NOCULL, MV_IGNOREZ, MV_TRANSLUCENT = 0x80, 0x100, 0x2000, 0x8000, 0x200000
local depthFix = true
local matCache = {}
local function matInfo(name)
  local mi = matCache[name]
  if mi then return mi end
  local m = Material(name)
  local fl = m:GetInt("$flags") or 0
  local alpha = m:GetFloat("$alpha") or 1
  mi = {name = name, shader = m:GetShader(), err = m:IsError(),
    tr = bit.band(fl, MV_TRANSLUCENT) ~= 0, add = bit.band(fl, MV_ADDITIVE) ~= 0,
    at = bit.band(fl, MV_ALPHATEST) ~= 0, nc = bit.band(fl, MV_NOCULL) ~= 0,
    iz = bit.band(fl, MV_IGNOREZ) ~= 0, alpha = math.Round(alpha, 3)}
  mi.nodepth = (not mi.add) and (mi.tr or mi.iz or alpha < 0.99)
  if mi.nodepth then
    local t = m:GetTexture("$basetexture")
    local tex = (t and not t:IsError()) and t:GetName() or "models/debug/debugwhite"
    mi.dmat = CreateMaterial("rfxd_" .. util.CRC(name), "VertexLitGeneric", {["$basetexture"] = tex,
      ["$alphatest"] = 1, ["$alphatestreference"] = 0.5, ["$nocull"] = mi.nc and 1 or 0, ["$model"] = 1})
  end
  matCache[name] = mi
  return mi
end

local function modelMats(e)
  local list, dm = {}, nil
  for i, name in ipairs(e:GetMaterials() or {}) do
    local mi = matInfo(name)
    list[#list + 1] = mi
    if mi.dmat then dm = dm or {}; dm[i - 1] = mi.dmat end
  end
  return list, dm
end

local function depthPass(self, flags)
  self:DrawModel(flags)
  if not depthFix or not self.rfx_dmats then return end
  render.OverrideColorWriteEnable(true, false)
  render.OverrideAlphaWriteEnable(true, false)
  render.OverrideDepthEnable(true, true)
  for i, m in pairs(self.rfx_dmats) do render.MaterialOverrideByIndex(i, m) end
  self:DrawModel(flags)
  render.MaterialOverrideByIndex()
  render.OverrideDepthEnable(false, false)
  render.OverrideAlphaWriteEnable(false, false)
  render.OverrideColorWriteEnable(false, false)
end

local function matSummary(list)
  local s = {n = #list, tr = 0, add = 0, at = 0, nc = 0, iz = 0, nodepth = 0, err = 0, names = {}}
  for _, mi in ipairs(list) do
    for _, kf in ipairs({"tr", "add", "at", "nc", "iz", "nodepth", "err"}) do if mi[kf] then s[kf] = s[kf] + 1 end end
    if mi.tr or mi.add or mi.iz or mi.nodepth then s.names[#s.names + 1] = mi.name .. "|" .. (mi.shader or "") end
  end
  return s
end

-- map entities (prop_physics / prop_dynamic / ph_ props) with see-through materials get the same depth pass;
-- prop_static and brush glass can't be overridden from Lua: the trace grid marks those pixels invalid instead
local function fixMapProps()
  for _, e in ipairs(ents.GetAll()) do
    if IsValid(e) and not e.rfx_seen and e ~= LocalPlayer() then
      e.rfx_seen = true
      local mdl = e:GetModel()
      if mdl and string.EndsWith(string.lower(mdl), ".mdl") and not e.RenderOverride then
        local _, dm = modelMats(e)
        if dm then e.rfx_dmats = dm; e.RenderOverride = depthPass; dbg.propfix = (dbg.propfix or 0) + 1 end
      end
    end
  end
end

-- ------------------------------------------------------------------ depth copy point
-- The refrakt injector copies the depth image at the end of a render pass that holds >= half the draws of
-- the previous frame's biggest pass on it. Source splits the main view over several passes (3D skybox, opaque
-- world, then translucents after a framebuffer copy), so the copied pass was often the skybox or the opaque
-- part only: whole characters, walls, translucent models missing from depth, or another view entirely.
-- Fix: at the very end of the main 3D view issue FLUSH_N zero-area draws (no pixels, no state change), which
-- makes that last pass - whose depth content is complete - the biggest one, so it is the one copied.
local flushOn = false
local flushMesh, flushMat
hook.Add("PostDrawTranslucentRenderables", "refrakt_flush", function(bDepth, bSky)
  if bDepth or bSky or not flushOn or not view or not cfg then return end
  -- main view only: water reflection/refraction and monitor views render into their own targets (or from a
  -- mirrored eye) but share the depth image; flushing there would make them the copied pass
  if render.GetRenderTarget() ~= nil or EyePos():DistToSqr(view.origin) > 4 then dbg.rtskip = (dbg.rtskip or 0) + 1; return end
  dbg.flush = (dbg.flush or 0) + 1
  -- a static mesh (one small real triangle) drawn N times behind the camera: every Draw is its own draw
  -- call that produces no pixels (dynamic render.DrawQuad calls and degenerate triangles never reached the
  -- GPU as separate draws)
  if not flushMesh then
    flushMesh = Mesh()
    mesh.Begin(flushMesh, MATERIAL_TRIANGLES, 1)
    mesh.Position(Vector(0, 0, 0)); mesh.Color(0, 0, 0, 0); mesh.AdvanceVertex()
    mesh.Position(Vector(0, 1, 0)); mesh.Color(0, 0, 0, 0); mesh.AdvanceVertex()
    mesh.Position(Vector(0, 0, 1)); mesh.Color(0, 0, 0, 0); mesh.AdvanceVertex()
    mesh.End()
  end
  local mt = Matrix()
  mt:SetTranslation(view.origin - view.angles:Forward() * 50)
  -- opaque, depth-tested material: DXVK drops the depth attachment for draws without depth test, and those
  -- draws then do not count on the depth image (render.SetColorMaterial() is not depth tested)
  flushMat = flushMat or CreateMaterial("rfx_flush", "UnlitGeneric", {["$basetexture"] = "color/white"})
  render.SetMaterial(flushMat)
  cam.PushModelMatrix(mt)
  for _ = 1, (cfg.flush_n or 2500) do flushMesh:Draw() end
  cam.PopModelMatrix()
end)

local function spawnOne(m, pos, yaw, ragdoll, group, poses)
  if not bad[m.mdl] and not ok_[m.mdl] then
    if file.Exists(m.mdl, "GAME") then util.PrecacheModel(m.mdl); ok_[m.mdl] = true end
  end
  if bad[m.mdl] or not ok_[m.mdl] then
    if not bad[m.mdl] then dbg.invalid = dbg.invalid + 1; print("[refrakt] invalid model", m.mdl, file.Exists(m.mdl, "GAME")) end
    bad[m.mdl] = true
    return nil
  end
  dbg.spawned = dbg.spawned + 1
  if not mdlSeen[m.mdl] then mdlSeen[m.mdl] = true; nMdl = nMdl + 1 end
  local e, kind, seq
  if ragdoll then
    e = ClientsideRagdoll(m.mdl)
    if not IsValid(e) then return nil end
    kind = "ragdoll"; seq = "ragdoll"
    e:SetNoDraw(false)
    local off = pos + Vector(0, 0, rnd(20, 60)) - e:GetPos()
    for i = 0, e:GetPhysicsObjectCount() - 1 do
      local ph = e:GetPhysicsObjectNum(i)
      if IsValid(ph) then
        ph:SetPos(ph:GetPos() + off)
        ph:Wake()
        ph:ApplyForceCenter(VectorRand() * ph:GetMass() * rnd(50, 400))
      end
    end
  else
    e = ClientsideModel(m.mdl, RENDERGROUP_OPAQUE)
    if not IsValid(e) then return nil end
    if e:GetModel() ~= m.mdl or e:GetBoneCount() < 2 then
      print("[refrakt] model did not load", m.mdl, e:GetModel(), e:GetBoneCount())
      e:Remove(); bad[m.mdl] = true; dbg.invalid = dbg.invalid + 1
      return nil
    end
    kind = "pose"
    e:SetPos(pos)
    e:SetAngles(Angle(0, yaw, 0))
    seq = poseModel(e, poses)
    if not seq then
      print("[refrakt] no idle/anim sequences (T-pose), dropped", m.mdl)
      e:Remove(); bad[m.mdl] = true; dbg.tpose = (dbg.tpose or 0) + 1
      return nil
    end
    e:SetupBones()
    -- sequence found but not applied (broken $includemodel): both upper arms straight out sideways
    local flat = 0
    for _, sd in ipairs({"L_", "R_"}) do
      local a = e:LookupBone("ValveBiped.Bip01_" .. sd .. "UpperArm")
      local b = e:LookupBone("ValveBiped.Bip01_" .. sd .. "Forearm")
      local h = e:LookupBone("ValveBiped.Bip01_" .. sd .. "Hand")
      if a and b and h then
        local pa, pb, ph = e:GetBonePosition(a), e:GetBonePosition(b), e:GetBonePosition(h)
        if pa and pb and ph and math.abs((pb - pa):GetNormalized().z) < 0.2 and math.abs((ph - pb):GetNormalized().z) < 0.2 then
          flat = flat + 1
        end
      end
    end
    if flat == 2 then
      e:Remove(); dbg.tpose = (dbg.tpose or 0) + 1
      return nil
    end
    -- inside valid boundaries: the model's hull is clear of world and props, and no bone pokes through a wall
    local mn, mx = e:OBBMins(), e:OBBMaxs()
    local r = math.Clamp(math.max(-mn.x, -mn.y, mx.x, mx.y) * 0.75, 8, 40)
    local hh = math.Clamp(mx.z, 30, 120)
    local hull = util.TraceHull({start = pos + Vector(0, 0, 4), endpos = pos + Vector(0, 0, 5),
      mins = Vector(-r, -r, 0), maxs = Vector(r, r, hh * 0.95), mask = MASK_SOLID, filter = LocalPlayer()})
    local clear = not (hull.Hit or hull.StartSolid)
    if clear then
      local mid = pos + Vector(0, 0, hh * 0.5)
      for bi = 0, e:GetBoneCount() - 1 do
        local P = e:GetBonePosition(bi)
        if P and P:DistToSqr(mid) > 4 then
          local tr = util.TraceLine({start = mid, endpos = P, mask = MASK_SOLID, filter = LocalPlayer()})
          if tr.Hit or tr.StartSolid then clear = false; break end
        end
      end
    end
    if not clear then
      e:Remove(); dbg.clip = (dbg.clip or 0) + 1
      return nil
    end
  end
  local scale = 1
  if kind == "pose" and math.random() < (cfg.scale_frac or 0) then -- uniform model scale only (no bone edits)
    scale = rnd(0.9, 1.1)
    e:SetModelScale(scale, 0)
  end
  if kind == "pose" then e:SetupBones() end
  local mats, dm = modelMats(e)
  e.rfx_dmats = dm
  e.RenderOverride = depthPass
  ents_[#ents_ + 1] = e
  cur[#cur + 1] = {e = e, mdl = m.mdl, item = m.item, split = m.split, kind = kind, seq = seq, yaw = yaw,
    mats = matSummary(mats),
    scale = scale, bone = nil,
    stylized_model = m.stylized or false}
  return e
end

local cur_light = 0
local function lumAt(p) -- lighting (linear) arriving at p from the map's lights/lightmaps
  local c = render.GetLightColor(p)
  return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
end

local SHOTS = {{"full", 0.50}, {"medium", 0.25}, {"close", 0.15}, {"wide", 0.10}}
local HERO_SHOTS = {{"close", 0.35}, {"medium", 0.25}, {"full", 0.36}, {"wide", 0.04}}
local function pickShot()
  local r = math.random()
  for _, s in ipairs(cfg.hero and HERO_SHOTS or SHOTS) do
    if r < s[2] then return s[1] end
    r = r - s[2]
  end
  return "full"
end

-- floor point near q, reachable from c without crossing walls (nil if none)
local function placeAt(c, q)
  local up = Vector(0, 0, 40)
  local d = q - c; d.z = 0
  if d:Length() < 1 then return c end
  local tr = util.TraceLine({start = c + up, endpos = q + up, mask = MASK_PLAYERSOLID, filter = LocalPlayer()})
  local p = tr.HitPos
  if tr.Hit then p = p - d:GetNormalized() * 16 end
  local f = floorBelow(p)
  if f and math.abs(f.z - c.z) > 120 then return nil end
  return f
end

-- lineup: 3-8 characters side by side (straight row, shallow V or two staggered rows), evenly spaced, upright,
-- all facing the front camera direction vy. Every slot must be flat floor reachable from the centre.
local lineupN = 0
local function spawnLineup(c, pool, group, vy)
  local n = cfg.hero and math.random(3, 5) or math.random(3, 8) -- hero: close lineups
  local sp = cfg.hero and rnd(34, 48) or rnd(48, 72)
  local r = math.random()
  local layout = (r < 0.55) and "row" or (r < 0.78) and "v" or "staggered"
  local fwd = Angle(0, vy, 0):Forward()
  local side = Angle(0, vy + 90, 0):Forward()
  local slots = {}
  if layout == "staggered" then
    local nf = math.ceil(n / 2)
    for i = 1, n do
      local row = (i <= nf) and 0 or 1
      local j, m = (row == 0) and i or (i - nf), (row == 0) and nf or (n - nf)
      local off = (j - (m + 1) / 2) * sp + ((row == 1 and m == nf) and sp * 0.5 or 0)
      slots[#slots + 1] = {off, -row * sp * 1.1}
    end
  else
    for i = 1, n do
      local off = (i - (n + 1) / 2) * sp
      slots[#slots + 1] = {off, (layout == "v") and -math.abs(off) * 0.35 or 0}
    end
  end
  local up = Vector(0, 0, 30)
  local pos = {}
  for i, sl in ipairs(slots) do
    local q = c + side * sl[1] + fwd * sl[2]
    local f = floorBelow(q + Vector(0, 0, 40))
    if not f or math.abs(f.z - c.z) > 8 then return false end
    local tr = util.TraceLine({start = c + up, endpos = f + up, mask = MASK_SOLID, filter = LocalPlayer()})
    if tr.Hit then return false end
    pos[i] = f
  end
  local usedM = {}
  for i = 1, n do
    local e
    for _ = 1, 4 do
      local m = pick(pool)
      if not usedM[m.item or m.mdl] or #pool < n then -- one model per item (skins of a pack are the same character)
        e = spawnOne(m, pos[i], vy + rnd(-6, 6), false, group or "any", LINEUP_POSES)
        if e then usedM[m.item or m.mdl] = true; break end
      end
    end
    if not e then return false end
  end
  lineupN = lineupN + 1
  cur.lineup = {id = rnd_i * 100000 + lineupN, n = n, layout = layout, spacing = math.Round(sp, 1)}
  return true
end

local function buildScene()
  clearScene()
  local group
  if cfg.map_split == "test" then group = nil
  else group = (math.random() < (cfg.test_model_frac or 0.15)) and "test" or "train" end
  local pool = {}
  for _, m in ipairs(models) do
    if (group == nil or m.split == group) and not bad[m.mdl] and (m.rset or 1) == ((rnd_i - 1) % nsets) + 1 then
      pool[#pool + 1] = m
    end
  end
  if #pool == 0 then -- this set has none of the group left: any set
    for _, m in ipairs(models) do
      if (group == nil or m.split == group) and not bad[m.mdl] then pool[#pool + 1] = m end
    end
  end
  if #pool == 0 then return false end
  -- framing v2: pick the shot type first, then lay characters out in depth relative to the
  -- camera direction so front characters partly occlude back ones.
  local shot = pickShot()
  local lineupWant = cfg.mode ~= "clip" and math.random() < (cfg.lineup_frac or 0)
  local studioWant = cfg.mode ~= "clip" and math.random() < (cfg.studio_frac or 0)
  local forceVoid = false
  if pendingKind and cfg.mode ~= "clip" then
    lineupWant = false; studioWant = pendingKind == "studio"; forceVoid = pendingKind == "void"
    pendingKind = nil
  end
  if lineupWant then shot = "lineup"; studioWant = math.random() < (cfg.lineup_studio_frac or 0.35) end
  if studioWant then shot = (math.random() < 0.65) and "full" or "medium" end
  -- void studio: characters float inside a flat backdrop box just behind them (no floor)
  local voidWant = forceVoid or (cfg.mode ~= "clip" and not lineupWant and not studioWant and math.random() < (cfg.void_frac or 0))
  if voidWant then shot = (math.random() < 0.5) and "full" or "medium" end
  local n
  if cfg.hero and not lineupWant then
    if studioWant or voidWant then n = (math.random() < 0.5) and 1 or math.random(2, 4)
    else n = (math.random() < 0.45) and 1 or math.random(3, 8) end
  end
  if cfg.hero and n == 1 and shot == "wide" then shot = "full" end
  if n then -- hero: decided above
  elseif voidWant then n = (math.random() < 0.55) and 1 or math.random(2, 3)
  elseif studioWant then n = math.random(1, 3)
  elseif shot == "wide" then n = math.random(3, 6)
  elseif math.random() < 0.12 then n = 1
  else n = math.random(2, 5) end
  -- prefer lit spots (dark maps): first of up to 8 floor points with enough light, else the brightest
  -- spread scene centres over the whole map: at least spotR from the earlier centres of this load,
  -- among those prefer lit spots (dark maps)
  local c, best, cfar = nil, -1, false
  local r2 = spotR * spotR
  for _ = 1, 24 do
    local q = pick(floor)
    local far = true
    for i = #used, math.max(1, #used - 700), -1 do
      if used[i]:DistToSqr(q) < r2 then far = false; break end
    end
    if far or not cfar then
      local l = lumAt(q + Vector(0, 0, 40))
      if (far and not cfar) or l > best then c, best, cfar = q, l, far end
      if far and l >= 0.06 then break end
    end
  end
  if not cfar then spotR = math.max(40, spotR * 0.9) end -- map is full at this radius
  used[#used + 1] = c
  cur_light = best
  local ragdollShot = shot ~= "wide" and math.random() < (cfg.ragdoll_frac or 0.15)
  local vy = rnd(-180, 180) -- direction from the subject towards the camera
  local toCam = Angle(0, vy, 0):Forward()
  local side = Angle(0, vy + 90, 0):Forward()
  local occl = 0
  local usedI = {}
  if lineupWant then
    if not spawnLineup(c, pool, group, vy) then
      clearScene(); dbg.lineup_fail = (dbg.lineup_fail or 0) + 1; return false
    end
    n = 0
  end
  for i = 1, n do
    local pos = c
    for _ = 1, (i > 1) and 4 or 0 do -- secondary characters: up to 4 placement attempts
      local s = (cur[1] and cur[1].scale) or 1
      local depth, lat
      if cfg.hero and shot ~= "wide" then -- hero: packed, overlapping (depth edges between characters)
        depth = rnd(-110, 45); lat = rnd(-1, 1) * rnd(14, 75)
      elseif studioWant or voidWant then -- compact group: fits a studio frame with margin
        depth = rnd(-180, 60); lat = rnd(-1, 1) * rnd(25, 90)
      elseif shot == "wide" then
        depth = rnd(-300, 300); lat = rnd(-1, 1) * rnd(40, 350)
      elseif shot == "full" then
        depth = (math.random() < 0.3) and rnd(40, 140) or -rnd(40, 450); lat = rnd(-1, 1) * rnd(10, 110)
      elseif math.random() < 0.25 then -- medium/close: foreground occluder off to one side
        depth = rnd(20, 60); lat = (math.random() < 0.5 and -1 or 1) * rnd(18, 40)
      else
        depth = -rnd(40, 500); lat = rnd(-1, 1) * rnd(10, 160)
      end
      pos = placeAt(c, c + toCam * depth * s + side * lat * s)
      for _, o in ipairs(cur) do -- no interpenetrating characters (wall clamping bunches them up)
        if pos and pos:Distance2D(o.e:GetPos()) < 30 * math.max(s, o.scale or 1) then pos = nil end
      end
      if pos then
        if math.abs(lat) < 28 then occl = occl + 1 end
        break
      end
    end
    if pos then
      local yaw = (math.random() < 0.75) and (vy + rnd(-70, 70)) or rnd(-180, 180)
      if voidWant then yaw = vy + rnd(-60, 60) end -- mostly front and 3/4 views
      local m = pick(pool) -- distinct characters per frame: one model per workshop item (skins/variants of a pack)
      for _ = 1, 12 do
        if not usedI[m.item or m.mdl] then break end
        m = pick(pool)
      end
      usedI[m.item or m.mdl] = true
      spawnOne(m, pos, yaw, ragdollShot and (i == 1 or math.random() < 0.3), group or "any")
    end
  end
  if #cur == 0 then return false end
  if voidWant then -- float: lift the group off the floor so no ground plane is near the box
    local lift = rnd(80, 200)
    for _, ch in ipairs(cur) do
      local p0 = ch.e:GetPos()
      local tr = util.TraceLine({start = p0 + Vector(0, 0, 10), endpos = p0 + Vector(0, 0, lift + 110 * (ch.scale or 1)),
        mask = MASK_SOLID, filter = LocalPlayer()})
      if tr.Hit then lift = math.min(lift, (tr.HitPos.z - p0.z) - 110 * (ch.scale or 1)) end
    end
    if lift < 60 then dbg.void_rej = (dbg.void_rej or 0) + 1; dbg.void_why = "lift"; return false end
    for _, ch in ipairs(cur) do
      ch.e:SetPos(ch.e:GetPos() + Vector(0, 0, lift)); ch.e:InvalidateBoneCache(); ch.e:SetupBones()
    end
    cur.lift = lift
  end
  local charLum = math.huge
  for _, ch in ipairs(cur) do charLum = math.min(charLum, lumAt(ch.e:GetPos() + Vector(0, 0, 45 * (ch.scale or 1)))) end
  cur.char_light = charLum
  -- night maps: when the map light at the characters is ~0 for most of the first shots, the frames come out
  -- near-black (build drops them as dark) even with the added light: end the session early
  lumSeen = lumSeen + 1
  if charLum < (cfg.dark_lum or 0.01) then lumDark = lumDark + 1 end
  if lumSeen >= (cfg.dark_check_n or 40) and lumDark > (cfg.dark_frac or 0.7) * lumSeen and not endReason then
    endReason = "dark map"
  end
  if charLum < (cfg.char_lum_min or 0.08) then -- dark characters: always a light in front of them, bright
    dl = {pos = c + toCam * rnd(60, 160) + side * rnd(-80, 80) + Vector(0, 0, rnd(60, 140)),
      r = math.random(170, 255), g = math.random(170, 255), b = math.random(170, 255), bright = rnd(1, 2.5),
      size = rnd(500, 900)}
  elseif math.random() < (cfg.light_frac or 0.3) then
    dl = {pos = c + Vector(rnd(-120, 120), rnd(-120, 120), rnd(30, 140)), r = math.random(60, 255),
      g = math.random(60, 255), b = math.random(60, 255), bright = rnd(0.5, 2), size = rnd(200, 700)}
  end
  cur.group = group or "any"
  cur.shot = shot
  cur.studioWant = studioWant
  cur.voidWant = voidWant
  cur.vy = vy
  cur.occl_layout = occl
  return true
end

local function boneOr(e, name, fallback)
  local b = e:LookupBone(name)
  if b then
    local m = e:GetBoneMatrix(b)
    if m then return m:GetTranslation() end
  end
  return fallback
end

local function hfovOf(fov) -- GMod fov is horizontal at 4:3
  return 2 * math.deg(math.atan(math.tan(math.rad(fov) / 2) * (ScrW() / ScrH()) / (4 / 3)))
end

local function gfovOf(hfov) -- inverse of hfovOf: real horizontal fov -> GMod fov
  return 2 * math.deg(math.atan(math.tan(math.rad(hfov) / 2) * (4 / 3) / (ScrW() / ScrH())))
end

-- does the ray start->start+delta hit another (posed) character's scaled OBB? returns hit fraction or nil
local function charHit(start, delta, skip, loose)
  local best
  for _, c in ipairs(cur) do
    if c ~= skip and c.kind == "pose" and IsValid(c.e) then
      local sc = (c.scale or 1) * (loose or 0.8) * (c.bone and 1.3 or 1) -- bone presets grow past the OBB
      local _, _, f = util.IntersectRayWithOBB(start, delta, c.e:GetPos(), c.e:GetAngles(),
        c.e:OBBMins() * sc, c.e:OBBMaxs() * sc) -- 0.8: OBBs are loose around limbs
      if f and (not best or f < best) then best = f end
    end
  end
  return best
end

-- fraction of the main character's bone points that are inside the frame and not blocked by
-- world/props (traces) or other characters (OBB test)
local function visibleFrac(t, cam, ang, th, tv, cropped)
  local e = t.e
  local fw, rt, up = ang:Forward(), ang:Right(), ang:Up()
  local n, vis, inf = 0, 0, 0
  local nb = e:GetBoneCount()
  local step = math.max(1, math.floor(nb / 24))
  for b = 0, nb - 1, step do
    local m = e:GetBoneMatrix(b)
    if m then
      local p = m:GetTranslation()
      local v = p - cam
      local z = v:Dot(fw)
      n = n + 1
      if z > 4 and math.abs(v:Dot(rt)) < z * th and math.abs(v:Dot(up)) < z * tv then
        inf = inf + 1
        local tr = util.TraceLine({start = cam, endpos = p, mask = MASK_OPAQUE, filter = LocalPlayer()})
        if not tr.Hit or tr.Fraction > 0.97 then
          local f = charHit(cam, p - cam, t)
          if not f or f > 0.97 then vis = vis + 1 end
        end
      end
    end
  end
  -- medium/close shots crop the body on purpose: judge only the in-frame bones
  if cropped then return (inf >= 3) and vis / inf or 0 end
  if n == 0 then return 0 end
  return vis / n
end

-- fraction of a 5x5 grid of pixel rays that hit something (world, props or another character)
-- within NEAR units of the camera; the main character itself is allowed to be close
local NEAR = 26 -- ~0.5 m
local function nearCover(cam, ang, th, tv, dAim)
  local fw, rt, up = ang:Forward(), ang:Right(), ang:Up()
  local hit = 0
  for i = 0, 4 do
    for j = 0, 4 do
      local dir = (fw + rt * ((i / 2 - 1) * 0.9 * th) + up * ((1 - j / 2) * 0.9 * tv)):GetNormalized()
      local tr = util.TraceLine({start = cam, endpos = cam + dir * NEAR, mask = MASK_OPAQUE, filter = LocalPlayer()})
      -- other characters count as foreground blockers anywhere in front of the subject
      if tr.Hit or charHit(cam, dir * math.max(NEAR, 0.6 * dAim), cur[1], 1.0) then hit = hit + 1 end
    end
  end
  return hit / 25
end

-- screen position of world point P for camera (cam, ang, tan half fovs): u, v in -1..1, z
local function scr(P, cam, ang, th, tv)
  local q = P - cam
  local z = q:Dot(ang:Forward())
  if z < 1 then return nil end
  return q:Dot(ang:Right()) / (z * th), q:Dot(ang:Up()) / (z * tv), z
end

local function inFrame(P, cam, ang, th, tv, lim)
  local u, v = scr(P, cam, ang, th, tv)
  return u ~= nil and math.abs(u) <= lim and math.abs(v) <= lim
end

-- screen height (fraction of the frame) of the union of all characters' bones, clipped to the frame
local function groupHeight(cam, ang, th, tv)
  local lo, hi = math.huge, -math.huge
  for _, c in ipairs(cur) do
    local e = c.e
    if IsValid(e) then
      for b = 0, e:GetBoneCount() - 1 do
        local P = e:GetBonePosition(b)
        if P then
          local u, v = scr(P, cam, ang, th, tv)
          if u and math.abs(u) <= 1 then
            v = math.Clamp(v, -1, 1)
            lo, hi = math.min(lo, v), math.max(hi, v)
          end
        end
      end
    end
  end
  return hi > lo and (hi - lo) / 2 or 0
end

-- frame fraction covered by the screen box of an entity's bones (clipped to the frame; bones behind the
-- camera count as the whole frame)
local function screenArea(e, cam, ang, th, tv)
  if not IsValid(e) then return 0 end
  local u0, u1, v0, v1 = math.huge, -math.huge, math.huge, -math.huge
  for b = 0, e:GetBoneCount() - 1 do
    local P = e:GetBonePosition(b)
    if P then
      local u, v = scr(P, cam, ang, th, tv)
      if not u then
        if (P - cam):Dot(ang:Forward()) > -40 and P:Distance(cam) < 120 then return 1 end
      else
        u0, u1 = math.min(u0, u), math.max(u1, u)
        v0, v1 = math.min(v0, v), math.max(v1, v)
      end
    end
  end
  if u1 < u0 then return 0 end
  local w = math.Clamp(u1, -1, 1) - math.Clamp(u0, -1, 1)
  local h = math.Clamp(v1, -1, 1) - math.Clamp(v0, -1, 1)
  return math.max(0, w) * math.max(0, h) / 4
end

local function placeCamera()
  local t = cur[1]
  local e = t.e
  local s = t.scale or 1
  local rag = t.kind == "ragdoll"
  local feet = e:GetPos()
  local base = rag and boneOr(e, "ValveBiped.Bip01_Pelvis", feet) or feet
  local head = boneOr(e, "ValveBiped.Bip01_Head1", base + Vector(0, 0, 62 * s))
  local chest = boneOr(e, "ValveBiped.Bip01_Spine2", base + Vector(0, 0, 45 * s))
  if rag then feet = base end
  local height = rag and 40 * s or math.max(20, head.z - feet.z + 10 * s)
  local centroid = Vector(0, 0, 0)
  for _, c in ipairs(cur) do centroid = centroid + c.e:GetPos() end
  centroid = centroid / #cur + Vector(0, 0, 36)
  local shot = cur.shot or "full"
  for try = 1, 20 do
    local hfov = rnd(55, 90)
    local tv = math.tan(math.atan(math.tan(math.rad(hfov) / 2) * ScrH() / ScrW()))
    local vfov = 2 * math.deg(math.atan(tv))
    local aim, dist
    if shot == "full" then -- whole body in frame, 2-6 m (1 m ~ 52.5 u)
      aim = LerpVector(0.5, feet, head)
      dist = height / (2 * tv * (cfg.hero and rnd(0.6, 0.93) or rnd(0.4, 0.8))) -- main character 40-80 % (hero 60-93 %) of the frame height
    elseif shot == "medium" then -- waist up
      aim = LerpVector(rnd(0.2, 0.6), chest, head)
      dist = height * 0.32 / tv * rnd(0.95, 1.4)
    elseif shot == "close" then -- head and shoulders
      aim = head + VectorRand() * s
      dist = height * 0.17 / tv * rnd(0.9, 1.5)
    else -- wide: group at 6-20 m
      aim = centroid
      dist = rnd(315, 1050)
    end
    dist = math.max(dist, 12)
    local r = math.random()
    local ac = (r < 0.75) and "eye" or "high" -- standing eye height or a gentle high angle
    if rag and ac == "low" then ac = "eye" end
    local camz
    if ac == "low" then
      camz = feet.z + rnd(6, math.max(8, math.min(aim.z - feet.z - 4, 30 * s)))
    elseif ac == "eye" then
      camz = (shot == "wide") and (feet.z + rnd(55, 72)) or (head.z + rnd(-12, 6) * s)
    else
      local hi = (shot == "wide") and 35 or (shot == "full") and 25 or 20
      camz = aim.z + dist * math.tan(math.rad(rnd(8, hi)))
    end
    local yaw = cur.vy + ((try <= 5) and rnd(-30, 30) or rnd(-180, 180))
    local hd = math.sqrt(math.max(dist * dist - (camz - aim.z) ^ 2, (dist * 0.5) ^ 2))
    local want = aim + Angle(0, yaw, 0):Forward() * hd
    want.z = camz
    local dir = (want - aim):GetNormalized()
    local tr = util.TraceLine({start = aim, endpos = want, mask = MASK_OPAQUE, filter = LocalPlayer()})
    local cam = tr.Hit and (tr.HitPos - dir * 6) or want
    local d = cam:Distance(aim)
    local inside = bit.band(util.PointContents(cam), CONTENTS_SOLID + CONTENTS_WATER) ~= 0
    local tooNear = false
    for i = 2, #cur do
      local p, cs = cur[i].e:GetPos(), cur[i].scale or 1
      if p:Distance2D(cam) < 18 * cs and cam.z > p.z - 4 and cam.z < p.z + 75 * cs then tooNear = true end
    end
    if not inside and not tooNear and d >= want:Distance(aim) * 0.8 then
      local ang = (aim - cam):Angle()
      local jit = (shot == "close") and 0.06 or (shot == "full") and 0.08 or 0.15
      ang.p = ang.p + rnd(-1, 1) * vfov * jit
      ang.y = ang.y + rnd(-1, 1) * hfov * jit
      ang.r = (math.random() < 0.15) and rnd(-8, 8) or 0
      local th = math.tan(math.rad(hfov) / 2)
      local vis = visibleFrac(t, cam, ang, th, tv, shot == "medium" or shot == "close")
      local ncov = nearCover(cam, ang, th, tv, d)
      local okp, frac = true, nil
      if shot == "close" or shot == "medium" then -- pitch -25 (up) .. +25 (down), face in frame
        okp = ang.p >= -25 and ang.p <= 25 and inFrame(head, cam, ang, th, tv, 0.9)
      elseif shot == "full" then
        okp = ang.p >= -25 and ang.p <= 25
      else -- wide: gentle high angles allowed
        okp = ang.p >= -25 and ang.p <= 35
      end
      if not okp then dbg.angle_fail = (dbg.angle_fail or 0) + 1 end
      if okp then
        frac = groupHeight(cam, ang, th, tv)
        if cfg.hero and shot ~= "wide" then -- characters fill the frame
          okp = frac >= ((#cur == 1) and 0.6 or 0.4) and frac <= 0.95
        else
          okp = frac >= ((shot == "wide") and 0.06 or 0.3) and frac <= 0.85
        end
        if not okp then dbg.small = (dbg.small or 0) + 1 end
      end
      if okp and (cur.studioWant or cur.voidWant) then -- studio: whole group in frame with a margin, readable size
        okp = frac >= 0.3
        for _, c in ipairs(cur) do
          if not okp then break end
          for bi = 0, c.e:GetBoneCount() - 1 do
            local P = c.e:GetBonePosition(bi)
            if P then
              local u, v = scr(P, cam, ang, th, tv)
              if not u or math.abs(u) > 0.9 or v > 0.9 or (shot == "full" and v < -0.92) then okp = false; break end
            end
          end
        end
        if not okp then dbg.studio_frame = (dbg.studio_frame or 0) + 1 end
      end
      if okp then -- no secondary character as a frame-filling blob in front
        for i = 2, #cur do
          if screenArea(cur[i].e, cam, ang, th, tv) > (cfg.hero and 0.5 or 0.3) then okp = false; dbg.fg_blob = (dbg.fg_blob or 0) + 1; break end
        end
      end
      if okp and vis >= 0.6 and ncov <= 0.3 then
        view = {origin = cam, angles = ang, fov = gfovOf(hfov), shot = shot, dist = d, angle_class = ac,
          cam_h = cam.z - feet.z, pitch = ang.p, vis = vis, near_cover = ncov, group_h = frac}
        return true
      end
      dbg.vis_fail = (dbg.vis_fail or 0) + 1
    end
  end
  return false
end

-- depth probes: trace along the pixel rays of a 5x3 grid (world + static props only)
local function probes()
  local out = {}
  local hf = math.rad(hfovOf(view.fov))
  local tx = math.tan(hf / 2)
  local ty = tx * ScrH() / ScrW()
  local f, rt, up = view.angles:Forward(), view.angles:Right(), view.angles:Up()
  for _, u in ipairs({-0.8, -0.4, 0, 0.4, 0.8}) do
    for _, v in ipairs({-0.6, 0, 0.6}) do
      local dir = (f + rt * (u * tx) + up * (v * ty)):GetNormalized()
      local tr = util.TraceLine({start = view.origin, endpos = view.origin + dir * cfg.zfar, mask = MASK_OPAQUE, filter = LocalPlayer()})
      local z = (tr.HitPos - view.origin):Dot(f)
      out[#out + 1] = {u = u, v = v, z = math.Round(z, 2), hit = tr.Hit, sky = tr.HitSky, world = tr.HitWorld}
    end
  end
  return out
end

-- screen projections of a model's bones (same u/v convention as probes: u right, v up, in [-1, 1]) with
-- view-space z, so build_dataset can check that the depth buffer actually contains the model there
local function boneProj(e)
  local hf = math.rad(hfovOf(view.fov))
  local tx = math.tan(hf / 2)
  local ty = tx * ScrH() / ScrW()
  local f, rt, up = view.angles:Forward(), view.angles:Right(), view.angles:Up()
  local out = {}
  local nb = e:GetBoneCount()
  for b = 0, nb - 1 do
    local m = e:GetBoneMatrix(b)
    if m then
      local v = m:GetTranslation() - view.origin
      local z = v:Dot(f)
      if z > 1 then
        local u, w = v:Dot(rt) / (z * tx), v:Dot(up) / (z * ty)
        if math.abs(u) < 0.98 and math.abs(w) < 0.98 then
          out[#out + 1] = {math.Round(u, 4), math.Round(w, 4), math.Round(z, 1)}
        end
      end
    end
  end
  return out
end

-- dense trace grid (world, brush glass, static/physics prop collision hulls; client models are not hit):
-- view-space z per cell, -1 = sky / nothing / tool texture. build_dataset invalidates cells whose trace hit is
-- much closer than the depth buffer (a drawn surface that wrote no depth: glass, translucent props)
local GX, GY = 96, 54
local function traceGrid()
  local hf = math.rad(hfovOf(view.fov))
  local tx = math.tan(hf / 2)
  local ty = tx * ScrH() / ScrW()
  local f, rt, up = view.angles:Forward(), view.angles:Right(), view.angles:Up()
  local o = view.origin
  local q = {start = o, mask = MASK_SHOT, filter = LocalPlayer()}
  local parts = {}
  for j = 0, GY - 1 do
    local v = 1 - (j + 0.5) / GY * 2
    for i = 0, GX - 1 do
      local u = (i + 0.5) / GX * 2 - 1
      q.endpos = o + (f + rt * (u * tx) + up * (v * ty)):GetNormalized() * cfg.zfar
      local tr = util.TraceLine(q)
      local z = -1
      if tr.Hit and not tr.HitSky and not string.StartWith(string.upper(tr.HitTexture or ""), "TOOLS/") then
        z = math.floor((tr.HitPos - o):Dot(f) + 0.5)
      end
      parts[#parts + 1] = z
    end
  end
  return {gx = GX, gy = GY, z = table.concat(parts, ",")}
end

-- ------------------------------------------------------------------ studio scenes
-- Characters inside a single-colour enclosure (cyclorama box): backdrop, side walls, ceiling and usually a floor,
-- all big plates (real model geometry, writes depth), unlit (flat colour) or lit. cur.studio gets the plates' QC
-- sample points [u, v, view z] (nearest plate per ray); build_dataset checks them against the depth buffer.
local STUDIO_MDL = "models/hunter/plates/plate32x32.mdl" -- 1518 u square, HL2/GMod base content
local studioMat
local buildVoid -- defined below (void studio)
local function studioColour()
  local r = math.random()
  if r < 0.12 then return {0.02, 0.02, 0.02}, "black" end
  if r < 0.30 then return {1, 1, 1}, "white" end
  if r < 0.40 then local g = rnd(0.25, 0.75); return {g, g, g}, "grey" end
  local c = HSVToColor(rnd(0, 360), rnd(0.6, 1), rnd(0.6, 1))
  return {c.r / 255, c.g / 255, c.b / 255}, "saturated"
end

-- the flat UnlitGeneric plate drew its colour but often left the depth of whatever map geometry (grass, trees)
-- lies behind it: redraw it depth-only with a forced depth write, like the characters' depthPass
local plateDepthMat
local function plateDepth(self)
  plateDepthMat = plateDepthMat or CreateMaterial("rfx_studio_depth", "VertexLitGeneric",
    {["$basetexture"] = "color/white", ["$model"] = 1, ["$nocull"] = 1})
  render.OverrideColorWriteEnable(true, false)
  render.OverrideAlphaWriteEnable(true, false)
  render.OverrideDepthEnable(true, true)
  render.MaterialOverride(plateDepthMat)
  self:DrawModel()
  render.MaterialOverride(nil)
  render.OverrideDepthEnable(false, false)
  render.OverrideAlphaWriteEnable(false, false)
  render.OverrideColorWriteEnable(false, false)
end

local function plateEnt(pos, ang, scale, col, unlit, mat, translucent)
  local e = ClientsideModel(STUDIO_MDL, translucent and RENDERGROUP_TRANSLUCENT or RENDERGROUP_OPAQUE)
  if not IsValid(e) then return nil end
  e:SetPos(pos); e:SetAngles(ang); e:SetModelScale(scale, 0)
  local mn, mx = e:GetModelBounds()
  e:SetRenderBounds(mn * scale, mx * scale)
  if unlit then
    studioMat = studioMat or CreateMaterial("rfx_studio_flat", "UnlitGeneric", {["$basetexture"] = "color/white", ["$model"] = 1})
    e.RenderOverride = function(self)
      render.MaterialOverride(mat or studioMat); render.SetColorModulation(col[1], col[2], col[3])
      self:DrawModel()
      render.SetColorModulation(1, 1, 1); render.MaterialOverride(nil)
      plateDepth(self)
    end
  else
    e:SetMaterial("models/debug/debugwhite")
    e:SetColor(Color(col[1] * 255, col[2] * 255, col[3] * 255))
    e.RenderOverride = function(self) self:DrawModel(); plateDepth(self) end
  end
  ents_[#ents_ + 1] = e
  return e
end

-- nearest plate hit per pixel ray of the 12x7 QC grid: {u, v, z (view-space depth) or nil, ray}
local function enclosureRays(planes)
  local out = {}
  local o, a = view.origin, view.angles
  local F, R, U = a:Forward(), a:Right(), a:Up()
  local tx = math.tan(math.rad(hfovOf(view.fov)) / 2)
  local ty = tx * ScrH() / ScrW()
  for iy = 0, 6 do
    for ix = 0, 11 do
      local u, v = -0.92 + ix * (1.84 / 11), -0.9 + iy * (1.8 / 6)
      local d = F + R * (u * tx) + U * (v * ty) -- d . F = 1, so the ray parameter t is the view z
      local best
      for _, pl in ipairs(planes) do
        local den = d:Dot(pl.N)
        if math.abs(den) > 1e-4 then
          local t = (pl.P - o):Dot(pl.N) / den
          if t > 4 and (not best or t < best) then
            local q = o + d * t - pl.P
            if math.abs(q:Dot(pl.a1)) < pl.hw * 0.98 and math.abs(q:Dot(pl.a2)) < pl.hw * 0.98 then best = t end
          end
        end
      end
      out[#out + 1] = {u, v, best, d}
    end
  end
  return out
end

-- plates in camera coordinates (x right, y up, z forward; the same frame as the QC rays) for the per-pixel
-- analytic depth check in build_dataset: P centre, N normal, a1/a2 in-plane axes, hw half extent
local function camPlanes(planes, useFloor, zf)
  local o, a = view.origin, view.angles
  local F, R, U = a:Forward(), a:Right(), a:Up()
  local function cv(v) return {math.Round(v:Dot(R), 4), math.Round(v:Dot(U), 4), math.Round(v:Dot(F), 4)} end
  local out = {}
  for _, pl in ipairs(planes) do
    out[#out + 1] = {name = pl.name, P = cv(pl.P - o), N = cv(pl.N), a1 = cv(pl.a1), a2 = cv(pl.a2), hw = math.Round(pl.hw, 1)}
  end
  if not useFloor then -- the map floor stands in for the floor plate: unbounded plane
    out[#out + 1] = {name = "mapfloor", P = cv(Vector(o.x, o.y, zf) - o), N = cv(Vector(0, 0, 1)), hw = 0}
  end
  return out
end

local function buildStudio()
  local o = view.origin
  local fwd = view.angles:Forward(); fwd.z = 0
  if fwd:LengthSqr() < 1e-3 then return false end
  fwd:Normalize()
  local yaw = fwd:Angle().y
  local side = Angle(0, yaw, 0):Right()
  local function rej(why) dbg.studio_rej = (dbg.studio_rej or 0) + 1; dbg.studio_why = why; return false end
  -- studio: full / medium shots of a readable group, whole group inside the frame with a margin
  if not cur.lineup and ((view.shot ~= "full" and view.shot ~= "medium") or (view.group_h or 0) < 0.3) then
    return rej("shot")
  end
  if not cur.lineup then
    local F, Rr, Uu = view.angles:Forward(), view.angles:Right(), view.angles:Up()
    local tx0 = math.tan(math.rad(hfovOf(view.fov)) / 2)
    local ty0 = tx0 * ScrH() / ScrW()
    for _, c in ipairs(cur) do
      local e = c.e
      for bi = 0, e:GetBoneCount() - 1 do
        local P = e:GetBonePosition(bi)
        if P then
          local q = P - o
          local z = q:Dot(F)
          if z < 4 then return rej("frame") end
          local u, v = q:Dot(Rr) / (z * tx0), q:Dot(Uu) / (z * ty0)
          if math.abs(u) > 0.9 or v > 0.9 or (view.shot == "full" and v < -0.92) then return rej("frame") end
        end
      end
    end
  end
  -- enclosure (cyclorama box) in the camera's horizontal frame: backdrop right behind the group, side walls and
  -- ceiling inside the room's clearance (so the map's own walls cannot show), floor plate under the group
  local far, zmin, lat = 0, math.huge, 0
  for _, c in ipairs(cur) do
    local p = c.e:GetPos()
    far = math.max(far, (p - o):Dot(fwd) + 40 * (c.scale or 1))
    zmin = math.min(zmin, p.z)
    lat = math.max(lat, math.abs((p - o):Dot(side)) + 30 * (c.scale or 1))
  end
  if o.z < zmin + 4 then return rej("cam low") end
  local dist = far + rnd(30, 160)
  local tx = math.tan(math.rad(hfovOf(view.fov)) / 2)
  local ty = tx * ScrH() / ScrW()
  local zf = zmin + 0.6
  -- clearance: sideways and upwards from points along the axis
  local L = dist * tx * 1.3 + 120
  local H = zmin + math.max(o.z - zmin, 0) + dist * (ty + 0.5) + 200
  for _, fx in ipairs({0.05, 0.4, 0.75, 1.0}) do
    local base = Vector(o.x, o.y, zmin + 40) + fwd * (dist * fx)
    for _, sg in ipairs({-1, 1}) do
      local tr = util.TraceLine({start = base, endpos = base + side * (sg * L), mask = MASK_OPAQUE, filter = LocalPlayer()})
      if tr.Hit and not tr.HitSky then L = math.min(L, (tr.HitPos - base):Length() - 8) end
    end
    local tr = util.TraceLine({start = base, endpos = Vector(base.x, base.y, H), mask = MASK_OPAQUE, filter = LocalPlayer()})
    if tr.Hit and not tr.HitSky then H = math.min(H, tr.HitPos.z - 8) end
  end
  if L < lat + 10 or L < 60 then return rej("narrow") end
  if H < o.z + 8 or H < zmin + 90 then return rej("low ceiling") end
  local useFloor = cur.lineup or math.random() < 0.8 -- lineup grounds are often sloped (the QC assumes a flat map floor)
  local x0 = -160 -- side walls, floor and ceiling start behind the camera
  local span = math.max(dist + 20 - x0, 2 * L + 40, H - zf + 40)
  local hw = span / 2 + 40
  local scale = hw / 759
  local function at(x, y, z) return Vector(o.x, o.y, 0) + fwd * x + side * y + Vector(0, 0, z) end
  local xm, zm = (x0 + dist + 20) / 2, (zf + H) / 2
  local up = Vector(0, 0, 1)
  local planes = {
    {name = "back", P = at(dist, 0, zm), N = -fwd, a1 = side, a2 = up, ang = Angle(90, yaw, 0)},
    {name = "left", P = at(xm, -L, zm), N = side, a1 = fwd, a2 = up, ang = Angle(0, yaw, 90)},
    {name = "right", P = at(xm, L, zm), N = -side, a1 = fwd, a2 = up, ang = Angle(0, yaw, 90)},
    {name = "ceiling", P = at(xm, 0, H), N = -up, a1 = fwd, a2 = side, ang = Angle(0, yaw, 0)},
  }
  if useFloor then
    planes[#planes + 1] = {name = "floor", P = at(xm, 0, zf), N = up, a1 = fwd, a2 = side, ang = Angle(0, yaw, 0)}
  end
  for _, pl in ipairs(planes) do pl.hw = hw end
  -- the box must be empty: no map geometry (world, props) in front of the plates along the QC rays
  local rays = enclosureRays(planes)
  local bad_ = 0
  for _, r in ipairs(rays) do
    local d, t = r[4], r[3]
    if not useFloor and d.z < -1e-4 then -- the map floor stands in for the plate floor
      local tf = (zf - o.z) / d.z
      if tf > 4 and (not t or tf < t) then t = nil end
    end
    if t then
      local tr = util.TraceLine({start = o, endpos = o + d * (t * 0.97), mask = MASK_OPAQUE, filter = LocalPlayer()})
      if tr.Hit then bad_ = bad_ + 1 end
    end
    if bad_ > 1 then return rej("props in box") end
  end
  local col, cname = studioColour()
  local unlit = true -- lit plates take the map light at their origin (often outside the room): dark, uneven
  local wallCol = (math.random() < 0.7) and col or select(1, studioColour())
  local floorCol = (math.random() < 0.6) and col or select(1, studioColour())
  for _, pl in ipairs(planes) do
    local c = (pl.name == "back") and col or (pl.name == "floor") and floorCol or wallCol
    local pe = plateEnt(pl.P, pl.ang, scale, c, unlit)
    if not pe then return false end
    cur.studioEnts = cur.studioEnts or {}
    cur.studioEnts[#cur.studioEnts + 1] = pe
  end
  -- map entities (physics / dynamic props, items) inside the box: not drawn for this shot
  local lo, hi = Vector(math.huge, math.huge, math.huge), Vector(-math.huge, -math.huge, -math.huge)
  for _, q in ipairs({at(x0, -L, zf), at(x0, L, zf), at(dist, -L, zf), at(dist, L, zf), at(x0, -L, H), at(dist, L, H)}) do
    lo = Vector(math.min(lo.x, q.x), math.min(lo.y, q.y), math.min(lo.z, q.z))
    hi = Vector(math.max(hi.x, q.x), math.max(hi.y, q.y), math.max(hi.z, q.z))
  end
  local mine = {}
  for _, e in ipairs(ents_) do mine[e] = true end
  for _, e in ipairs(ents.FindInBox(lo, hi)) do
    if IsValid(e) and not mine[e] and e ~= LocalPlayer() and not e:IsWorld() and e:GetModel() and not e:GetNoDraw()
        and not e:IsWeapon() then
      e:SetNoDraw(true); hidden_[#hidden_ + 1] = e
    end
  end
  local pts = {}
  for _, r in ipairs(rays) do
    if r[3] then pts[#pts + 1] = {math.Round(r[1], 4), math.Round(r[2], 4), math.Round(r[3], 2)} end
  end
  cur.studio = {kind = "enclosure", colour = cname, rgb = col, unlit = unlit, dist = math.Round(dist, 1),
    half_width = math.Round(L, 1), ceiling = math.Round(H - zf, 1), floor = useFloor, scale = math.Round(scale, 3),
    pts = pts, depthfix = 1, tx = math.Round(tx, 5), ty = math.Round(ty, 5), planes = camPlanes(planes, useFloor, zf)}
  -- grass (detail props) and static props inside the box are not solid for the box test: off for this shot
  -- (everything outside the box is hidden by the plates anyway)
  propsDraw(false)
  dbg.studio = (dbg.studio or 0) + 1
  return true
end

-- character parts inside solid world (clipped by a wall / floor): bones, plus the bbox corners shrunk to 80 %
-- (OBBs are loose) at the entity's orientation, lifted 4 u off the floor
local function wallClip(e)
  if not IsValid(e) then return 0 end
  local n = 0
  for bi = 0, e:GetBoneCount() - 1 do
    local P = e:GetBonePosition(bi)
    if P and bit.band(util.PointContents(P), CONTENTS_SOLID) ~= 0 then n = n + 1 end
  end
  local mn, mx = e:OBBMins() * 0.8, e:OBBMaxs() * 0.8
  mn.z = math.max(mn.z, 4)
  for _, x in ipairs({mn.x, mx.x}) do
    for _, y in ipairs({mn.y, mx.y}) do
      for _, z in ipairs({mn.z, mx.z}) do
        if bit.band(util.PointContents(e:LocalToWorld(Vector(x, y, z))), CONTENTS_SOLID) ~= 0 then n = n + 1 end
      end
    end
  end
  return n
end

-- the fixed lineup views: {name, yaw offset from the front (deg), elevation (deg)}
local function lineupViews()
  local s34 = rnd(35, 50)
  return {{"front", rnd(-4, 4), rnd(0, 8)}, {"top", rnd(-10, 10), rnd(55, 65)}, {"left", 90 + rnd(-5, 5), rnd(3, 10)},
    {"right", -90 + rnd(-5, 5), rnd(3, 10)}, {"34", s34, rnd(10, 20)}, {"34", -s34, rnd(10, 20)}}
end

-- void studio: a box tight around the frustum just behind the characters. Back plate perpendicular to the view
-- axis at r x the farthest character depth (r 1.2-3); side / top / bottom plates where the frame edges reach
-- s x that depth, so the whole background lies at depths [s * D, D] (variant "perp": s = 1, constant depth).
-- Characters float (lifted), the map is hidden by the box. Same QC as the enclosure: QC rays must be clear of
-- map geometry, plates logged for the per-pixel analytic depth check.
local voidMats = nil
local function voidMat(kind)
  voidMats = voidMats or {}
  if voidMats[kind] ~= nil then return voidMats[kind] or nil end
  local m = false
  if kind == "gradient" then
    for _, t in ipairs({"gui/gradient_up", "gui/gradient_down", "gui/gradient", "vgui/gradient-u"}) do
      local mt = Material(t)
      if mt and not mt:IsError() then
        m = CreateMaterial("rfx_void_grad", "UnlitGeneric", {["$basetexture"] = mt:GetTexture("$basetexture"):GetName(),
          ["$translucent"] = 1, ["$vertexalpha"] = 1, ["$vertexcolor"] = 1, ["$model"] = 1}); break
      end
    end
  else
    for _, t in ipairs({"dev/dev_measuregeneric01b", "dev/dev_measuregeneric01", "dev/graygrid", "phoenix_storms/checkers_map"}) do
      local mt = Material(t)
      if mt and not mt:IsError() and mt:GetTexture("$basetexture") then
        m = CreateMaterial("rfx_void_pat", "UnlitGeneric", {["$basetexture"] = mt:GetTexture("$basetexture"):GetName(), ["$model"] = 1}); break
      end
    end
  end
  voidMats[kind] = m
  return m or nil
end

local function plateAng(N)
  local a = N:Angle()
  a:RotateAroundAxis(a:Right(), 90) -- the plate's thin axis (local up) along N
  return a
end

buildVoid = function()
  local o, a = view.origin, view.angles
  local F, R, U = a:Forward(), a:Right(), a:Up()
  local function rej(why) dbg.void_rej = (dbg.void_rej or 0) + 1; dbg.void_why = why; return false end
  local tx = math.tan(math.rad(hfovOf(view.fov)) / 2)
  local ty = tx * ScrH() / ScrW()
  local dmax = 0
  for _, c in ipairs(cur) do
    for bi = 0, c.e:GetBoneCount() - 1 do
      local P = c.e:GetBonePosition(bi)
      if P then dmax = math.max(dmax, (P - o):Dot(F)) end
    end
  end
  if dmax < 10 then return rej("depth") end
  dmax = dmax + 12 -- bones are inside the body: the surface reaches a bit farther
  local variant = (math.random() < 0.3) and "perp" or "box"
  local r = rnd(1.2, 3)
  local D = math.max(r * dmax, dmax + 20)
  local sMin = math.min(0.97, 1.08 * dmax / D)
  local sv = (variant == "perp") and 1.03 or rnd(math.max(sMin, 0.55), 0.97)
  if variant ~= "perp" and sv < sMin then sv = sMin end
  local X, Y = tx * sv * D, ty * sv * D
  local ext = 1.6 * math.max(tx, ty) * D + 40
  local zc = (sv * D + D) / 2
  local planes = {
    {name = "back", P = o + F * D, N = -F},
    {name = "left", P = o + F * zc - R * X, N = R},
    {name = "right", P = o + F * zc + R * X, N = -R},
    {name = "ceiling", P = o + F * zc + U * Y, N = -U},
    {name = "floor", P = o + F * zc - U * Y, N = U},
  }
  for _, pl in ipairs(planes) do
    pl.ang = plateAng(pl.N); pl.a1 = pl.ang:Forward(); pl.a2 = pl.ang:Right(); pl.hw = ext
  end
  -- the box must hold nothing of the map: QC rays clear up to the plate
  local rays = enclosureRays(planes)
  local bad_ = 0
  for _, ry in ipairs(rays) do
    if not ry[3] then return rej("hole") end
    local tr = util.TraceLine({start = o, endpos = o + ry[4] * (ry[3] * 0.97), mask = MASK_OPAQUE, filter = LocalPlayer()})
    if tr.Hit then bad_ = bad_ + 1 end
    if bad_ > 0 then return rej("map in box") end
  end
  local col, cname = studioColour()
  local pr = math.random()
  local pattern = (pr < 0.65) and "solid" or ((pr < 0.85) and "gradient" or "pattern")
  local wallCol = (math.random() < 0.6) and col or select(1, studioColour())
  local scale = ext / 759
  cur.studioEnts = cur.studioEnts or {}
  for _, pl in ipairs(planes) do
    local c = (pl.name == "back") and col or wallCol
    local mat = nil
    if pattern == "pattern" then mat = voidMat("pattern"); if not mat then pattern = "solid" end end
    local pe = plateEnt(pl.P, pl.ang, scale, c, true, mat)
    if not pe then return false end
    cur.studioEnts[#cur.studioEnts + 1] = pe
    if pattern == "gradient" and pl.name == "back" then -- second colour fading over the back plate
      local gm = voidMat("gradient")
      if gm then
        local c2 = select(1, studioColour())
        local ge = plateEnt(pl.P - F * 0.6, pl.ang, scale * 0.75, c2, true, gm, true)
        if ge then cur.studioEnts[#cur.studioEnts + 1] = ge end
      else pattern = "solid" end
    end
  end
  -- map entities inside the frustum box: hidden
  local lo, hi = Vector(o.x, o.y, o.z), Vector(o.x, o.y, o.z)
  for _, sx in ipairs({-1, 1}) do
    for _, sy in ipairs({-1, 1}) do
      local q = o + F * D + R * (sx * tx * D) + U * (sy * ty * D)
      lo = Vector(math.min(lo.x, q.x), math.min(lo.y, q.y), math.min(lo.z, q.z))
      hi = Vector(math.max(hi.x, q.x), math.max(hi.y, q.y), math.max(hi.z, q.z))
    end
  end
  local mine = {}
  for _, e in ipairs(ents_) do mine[e] = true end
  for _, e in ipairs(ents.FindInBox(lo, hi)) do
    if IsValid(e) and not mine[e] and e ~= LocalPlayer() and not e:IsWorld() and e:GetModel() and not e:GetNoDraw()
        and not e:IsWeapon() then
      e:SetNoDraw(true); hidden_[#hidden_ + 1] = e
    end
  end
  local pts = {}
  for _, ry in ipairs(rays) do pts[#pts + 1] = {math.Round(ry[1], 4), math.Round(ry[2], 4), math.Round(ry[3], 2)} end
  cur.void = true
  cur.studio = {kind = "void", variant = variant, colour = cname, rgb = col, pattern = pattern, unlit = true,
    dist = math.Round(D, 1), ratio = math.Round(D / dmax, 3), s = math.Round(sv, 3), lift = cur.lift and math.Round(cur.lift, 1),
    scale = math.Round(scale, 3), pts = pts, depthfix = 1, tx = math.Round(tx, 5), ty = math.Round(ty, 5),
    planes = camPlanes(planes, true, 0)}
  propsDraw(false)
  dbg.void = (dbg.void or 0) + 1
  return true
end

local function clearStudio()
  propsDraw(true)
  for _, e in ipairs(cur.studioEnts or {}) do if IsValid(e) then e:Remove() end end
  cur.studioEnts = nil
  for _, e in ipairs(hidden_) do if IsValid(e) then e:SetNoDraw(false) end end
  hidden_ = {}
  cur.studio = nil
end

-- camera for lineup view v: the whole group (all bones) inside |u|,|v| <= 0.85, line of sight to every character
local function lineupView(v)
  local lo, hi = Vector(math.huge, math.huge, math.huge), Vector(-math.huge, -math.huge, -math.huge)
  local pts = {}
  for _, ch in ipairs(cur) do
    for bi = 0, ch.e:GetBoneCount() - 1 do
      local P = ch.e:GetBonePosition(bi)
      if P then
        pts[#pts + 1] = P
        lo = Vector(math.min(lo.x, P.x), math.min(lo.y, P.y), math.min(lo.z, P.z))
        hi = Vector(math.max(hi.x, P.x), math.max(hi.y, P.y), math.max(hi.z, P.z))
      end
    end
  end
  if #pts == 0 then return false end
  local C = (lo + hi) / 2
  local R = 0
  for _, P in ipairs(pts) do R = math.max(R, P:Distance(C)) end
  local el = math.rad(v[3])
  local dir = Angle(0, cur.vy + v[2], 0):Forward() * math.cos(el) + Vector(0, 0, math.sin(el))
  for _, hfov in ipairs({rnd(55, 70), rnd(70, 85), 95}) do
    local th = math.tan(math.rad(hfov) / 2)
    local tv = th * ScrH() / ScrW()
    local dist = R / math.sin(math.atan(math.min(th, tv))) * (cfg.hero and 0.6 or 0.9)
    for _ = 1, 12 do
      local cam = C + dir * dist
      local ang = (C - cam):Angle()
      local fits = true
      for _, P in ipairs(pts) do
        local u, w = scr(P, cam, ang, th, tv)
        local lim = cfg.hero and 0.95 or 0.85
        if not u or math.abs(u) > lim or math.abs(w) > lim then fits = false; break end
      end
      if fits then
        local tr = util.TraceLine({start = C, endpos = cam, mask = MASK_SOLID, filter = LocalPlayer()})
        local inside = bit.band(util.PointContents(cam), CONTENTS_SOLID + CONTENTS_WATER) ~= 0
        if tr.Hit or inside then break end -- camera behind a wall: try a wider lens (closer)
        for _, ch in ipairs(cur) do
          local q = ch.e:GetPos() + Vector(0, 0, 40)
          local t2 = util.TraceLine({start = cam, endpos = q, mask = MASK_OPAQUE, filter = LocalPlayer()})
          if t2.Hit and t2.Fraction < 0.97 then fits = false; break end
        end
        if not fits then return false end -- map geometry in front of a character
        if nearCover(cam, ang, th, tv, cam:Distance(C)) > 0.3 then return false end
        view = {origin = cam, angles = ang, fov = gfovOf(hfov), shot = "lineup", lview = v[1], dist = cam:Distance(C),
          angle_class = v[1], cam_h = cam.z - lo.z, pitch = ang.p, vis = 1, near_cover = 0,
          group_h = groupHeight(cam, ang, th, tv)}
        return true
      end
      dist = dist * 1.12
    end
  end
  return false
end

-- next usable view of the current lineup (cur.vi counts through cur.views); rebuilds the studio per view
local function nextLineupView()
  cur.views = cur.views or lineupViews()
  cur.vi = cur.vi or 0
  while cur.vi < #cur.views do
    cur.vi = cur.vi + 1
    clearStudio()
    if lineupView(cur.views[cur.vi]) then
      if cur.studioWant then buildStudio() end
      return true
    end
    dbg.lview_fail = (dbg.lview_fail or 0) + 1
  end
  return false
end

local function shotRecord()
  local ms = {}
  for _, c in ipairs(cur) do
    if IsValid(c.e) then
      ms[#ms + 1] = {mdl = c.mdl, item = c.item, split = c.split, kind = c.kind, seq = c.seq,
        dist = math.Round(c.e:GetPos():Distance(view.origin), 1), scale = math.Round(c.scale or 1, 3),
        bone = c.bone, stylized_model = c.stylized_model, mats = c.mats, bp = boneProj(c.e), wall_clip = wallClip(c.e)}
    end
  end
  return util.TableToJSON({k = k, map = game.GetMap(), group = cur.group, shot = view.shot, models = ms,
    n_chars = #ms, angle_class = view.angle_class, cam_h = math.Round(view.cam_h or 0, 1),
    pitch = math.Round(view.pitch or 0, 2), occl_layout = cur.occl_layout, framing = "v3",
    hero = cfg.hero and 1 or nil,
    scene = cur.lineup and "lineup" or (cur.void and "void" or (cur.studio and "studio" or "map")), studio = cur.studio,
    view = view.lview, lineup = cur.lineup, group_h = view.group_h and math.Round(view.group_h, 3),
    char_light = cur.char_light and math.Round(cur.char_light, 4),
    vis_frac = math.Round(view.vis or 0, 3), near_cover = math.Round(view.near_cover or 0, 3),
    light_at = math.Round(cur_light or 0, 4), load_round = rnd_i, depth_fix = depthFix, flush = flushOn, ab = cur.ab, fixv = cfg.fixv,
    cam = V(view.origin), ang = {math.Round(view.angles.p, 3), math.Round(view.angles.y, 3), math.Round(view.angles.r, 3)},
    fov = view.fov, hfov = hfovOf(view.fov), w = ScrW(), h = ScrH(), znear = cfg.znear, zfar = cfg.zfar,
    light = dl and true or false, probes = probes(), grid = traceGrid(), t = SysTime()})
end

-- ------------------------------------------------------------------ clip mode (cfg.mode == "clip")
local ANIMS = {"walk_all", "run_all_01", "run_all_02", "menu_walk", "cwalk_all", "walk_suitcase", "run_magic",
  "zombie_walk_01", "idle_all_01", "idle_all_02", "idle_all_angry", "taunt_dance", "taunt_robot", "taunt_muscle",
  "taunt_laugh", "taunt_cheer", "taunt_salute", "taunt_zombie", "taunt_persistence", "seq_wave_smg1", "jump_land"}
local WALKS = {walk_all = true, run_all_01 = true, run_all_02 = true, menu_walk = true, cwalk_all = true,
  walk_suitcase = true, run_magic = true, zombie_walk_01 = true}
local BC = {x = 2, y = 2, cell = 6, n = 21} -- barcode: 1 0 | 16 bits FrameNumber%65536 MSB first | even parity | 0 1
local clip = nil   -- the running clip
local nclip = 0
local poseBuf = {}
local clipFail = 0

local function trig(on) file.Write(DIR .. "clip_rec.txt", on and "1" or "0") end

local function N4(x) return string.format("%.4f", x) end
local function JV(v) return "[" .. N4(v.x) .. "," .. N4(v.y) .. "," .. N4(v.z) .. "]" end

local function barcodeBits(v)
  local bits, par = {1, 0}, 0
  for j = 15, 0, -1 do
    local b = bit.band(bit.rshift(v, j), 1)
    bits[#bits + 1] = b; par = bit.bxor(par, b)
  end
  bits[#bits + 1] = par; bits[#bits + 1] = 0; bits[#bits + 1] = 1
  return bits
end

local function drawBarcode()
  if not clip then return end
  local bits = barcodeBits(FrameNumber() % 65536)
  cam.Start2D()
  for j, b in ipairs(bits) do
    surface.SetDrawColor(b * 255, b * 255, b * 255, 255)
    surface.DrawRect(BC.x + (j - 1) * BC.cell, BC.y, BC.cell, BC.cell)
  end
  cam.End2D()
end

-- pinhole projection of world point P for a camera (origin o, angles a, GMod fov) -> screen x, y, view z
local function proj(o, a, fov, P)
  local d = P - o
  local z = d:Dot(a:Forward())
  if z < 4 then return nil end
  local F = (ScrW() / 2) / math.tan(math.rad(hfovOf(fov)) / 2)
  return ScrW() / 2 + F * d:Dot(a:Right()) / z, ScrH() / 2 - F * d:Dot(a:Up()) / z, z
end

local function startAnim(c)
  local e = c.e
  local cand = {}
  for _, n in ipairs(ANIMS) do
    local s = e:LookupSequence(n)
    if s and s >= 0 then cand[#cand + 1] = {n, s} end
  end
  if #cand == 0 then return end
  local s = pick(cand)
  e:ResetSequence(s[2])
  e:SetPlaybackRate(0) -- cycle driven per frame by clipStep, never by the engine clock
  if WALKS[s[1]] then
    for pp, v in pairs({move_x = 1, move_y = 0}) do
      if e:LookupPoseParameter(pp) >= 0 then e:SetPoseParameter(pp, v) end
    end
  end
  local dur = math.max(e:SequenceDuration(s[2]) or 1, 0.2)
  local rate = rnd(0.7, 1.3)
  c.anim = true; c.seq = s[1]; c.c0 = math.random()
  c.dc = rate / (dur * (cfg.clip_fps or 30)) -- cycle per frame at the nominal clip frame rate
  c.p0 = e:GetPos()
  if WALKS[s[1]] then -- walk along the floor if a hull fits the whole way, else in place
    local spd = (e:GetSequenceGroundSpeed(s[2]) or 0) * rate * (c.scale or 1) / (cfg.clip_fps or 30)
    local dir = Angle(0, c.yaw, 0):Forward()
    local len = spd * 170
    if spd > 0 and len < 900 then
      local tr = util.TraceHull({start = c.p0 + Vector(0, 0, 10), endpos = c.p0 + Vector(0, 0, 10) + dir * len,
        mins = Vector(-16, -16, 0), maxs = Vector(16, 16, 60), mask = MASK_PLAYERSOLID, filter = LocalPlayer()})
      local fl = floorBelow(c.p0 + dir * len + Vector(0, 0, 40))
      if not tr.Hit and not tr.StartSolid and fl and math.abs(fl.z - c.p0.z) < 6 then
        c.wdir = dir; c.wspd = spd
      end
    end
  end
end

local function charBox(c)
  local e = c.e
  local mn, mx = e:WorldSpaceAABB()
  mn = Vector(mn.x, mn.y, mn.z); mx = Vector(mx.x, mx.y, mx.z)
  local p, sc = e:GetPos(), (c.scale or 1)
  for b = 0, e:GetBoneCount() - 1 do
    local m = e:GetBoneMatrix(b)
    if m then
      local q = m:GetTranslation()
      if q:DistToSqr(p) < (300 * sc) ^ 2 then
        mn.x = math.min(mn.x, q.x); mn.y = math.min(mn.y, q.y); mn.z = math.min(mn.z, q.z)
        mx.x = math.max(mx.x, q.x); mx.y = math.max(mx.y, q.y); mx.z = math.max(mx.z, q.z)
      end
    end
  end
  local pad = 14 * sc * (c.bone and 2.5 or 1)
  return mn - Vector(pad, pad, pad), mx + Vector(pad, pad, pad)
end

local function clipCam(u)
  local o, a, fov = clip.path(math.Clamp(u, 0, 1))
  return o, a, fov
end

local function flushPoses()
  if #poseBuf > 0 then file.Append(DIR .. "poses.txt", table.concat(poseBuf)); poseBuf = {} end
end

-- advance the clip to the current FrameNumber (idempotent within a frame: Think, PreRender and
-- CalcView all call it, whichever runs first in the frame does the work)
local function clipStep()
  local fn = FrameNumber()
  if not clip or clip.lastF == fn then return end
  clip.lastF = fn
  if not clip.f0 then clip.f0 = fn + clip.W; trig(true) end -- W warm-up frames, then frame 0 of the path
  local i = fn - clip.f0
  local o, a, fov = clipCam(i / clip.N)
  view = {origin = o, angles = a, fov = fov, shot = "clip"}
  local chs = {}
  for ci, c in ipairs(cur) do
    if IsValid(c.e) then
      if c.anim then
        c.e:SetCycle((c.c0 + i * c.dc) % 1)
        if c.wdir then c.e:SetPos(c.p0 + c.wdir * (c.wspd * math.Clamp(i, 0, clip.N))) end
        c.e:InvalidateBoneCache()
        c.e:SetupBones()
        c.box = nil
      end
      if not c.box then c.box = {charBox(c)} end
      chs[#chs + 1] = "{\"id\":" .. ci .. ",\"moving\":" .. tostring(c.anim and true or false) .. ",\"aabb\":[" ..
        JV(c.box[1]) .. "," .. JV(c.box[2]) .. "],\"pos\":" .. JV(c.e:GetPos()) .. ",\"yaw\":" .. N4(c.yaw) .. "}"
    end
  end
  if i <= clip.N + clip.tail then
    poseBuf[#poseBuf + 1] = "{\"frame\":" .. fn .. ",\"clip\":" .. clip.k .. ",\"i\":" .. i .. ",\"origin\":" .. JV(o) ..
      ",\"angles\":[" .. N4(a.p) .. "," .. N4(a.y) .. "," .. N4(a.r) .. "],\"fov\":" .. N4(fov) .. ",\"hfov\":" ..
      string.format("%.6f", hfovOf(fov)) .. ",\"znear\":" .. cfg.znear .. ",\"zfar\":" .. cfg.zfar .. ",\"w\":" .. ScrW() ..
      ",\"h\":" .. ScrH() .. ",\"barcode\":[" .. BC.x .. "," .. BC.y .. "," .. BC.n * BC.cell .. "," .. BC.cell ..
      "],\"chars\":[" .. table.concat(chs, ",") .. "],\"t\":" .. string.format("%.4f", SysTime()) .. "}\n"
    if #poseBuf >= 30 then flushPoses() end
  elseif not clip.recorded then
    clip.recorded = true
    trig(false); flushPoses()
  end
end

-- world points to measure image motion with: traced pixel rays from a few path cameras + characters
local function motionPoints(path)
  local pts, depths, sky, n = {}, {}, 0, 0
  for _, u in ipairs({0, 0.5, 1}) do
    local o, a, fov = path(u)
    local tx = math.tan(math.rad(hfovOf(fov)) / 2)
    local ty = tx * ScrH() / ScrW()
    for _, x in ipairs({-0.85, -0.4, 0, 0.4, 0.85}) do
      for _, y in ipairs({-0.75, 0, 0.75}) do
        local dir = (a:Forward() + a:Right() * (x * tx) + a:Up() * (y * ty)):GetNormalized()
        local tr = util.TraceLine({start = o, endpos = o + dir * 8000, mask = MASK_OPAQUE, filter = LocalPlayer()})
        n = n + 1
        if tr.Hit and not tr.HitSky then
          pts[#pts + 1] = tr.HitPos
          if u == 0.5 then depths[#depths + 1] = (tr.HitPos - o):Dot(a:Forward()) end
        else
          sky = sky + 1
        end
      end
    end
  end
  for _, c in ipairs(cur) do
    pts[#pts + 1] = c.e:GetPos() + Vector(0, 0, 40 * (c.scale or 1))
    pts[#pts + 1] = c.e:GetPos() + Vector(0, 0, 64 * (c.scale or 1))
  end
  table.sort(depths)
  return pts, depths[math.max(1, math.floor(#depths / 2))] or 0, sky / n
end

-- largest per-frame screen motion of the points over the path (px/frame at N frames)
local function maxMotion(path, pts, N)
  local m = 0
  local W, H = ScrW(), ScrH()
  for j = 0, 11 do
    local u = j / 12 * (1 - 1 / N)
    local o1, a1, f1 = path(u)
    local o2, a2, f2 = path(u + 1 / N)
    for _, P in ipairs(pts) do
      local x1, y1 = proj(o1, a1, f1, P)
      local x2, y2 = proj(o2, a2, f2, P)
      if x1 and x2 and x1 > -0.1 * W and x1 < 1.1 * W and y1 > -0.1 * H and y1 < 1.1 * H then
        m = math.max(m, math.sqrt((x2 - x1) ^ 2 + (y2 - y1) ^ 2))
      end
    end
  end
  return m
end

local function boxDist(P, mn, mx)
  local dx = math.max(mn.x - P.x, 0, P.x - mx.x)
  local dy = math.max(mn.y - P.y, 0, P.y - mx.y)
  local dz = math.max(mn.z - P.z, 0, P.z - mx.z)
  return math.sqrt(dx * dx + dy * dy + dz * dz)
end

-- every frame of the path: out of solids/water, the hull sweep between frames hits nothing,
-- clear of the characters (client models are not traced); the aim stays mostly in sight
local function pathClear(path, N, aim)
  local prev, seen, nseen = nil, 0, 0
  local hmin, hmax = Vector(-5, -5, -5), Vector(5, 5, 5)
  for i = 0, N do
    local o = path(i / N)
    if bit.band(util.PointContents(o), CONTENTS_SOLID + CONTENTS_WATER + CONTENTS_SLIME + CONTENTS_WINDOW) ~= 0 then return false end
    local tr = util.TraceHull({start = prev or o, endpos = o, mins = hmin, maxs = hmax, mask = MASK_SOLID, filter = LocalPlayer()})
    if tr.Hit or tr.StartSolid then return false end
    for _, c in ipairs(cur) do
      local mn, mx = c.e:WorldSpaceAABB()
      local reach = (c.wdir and c.wspd * N or 0) + 8
      if boxDist(o, mn - Vector(reach, reach, 0), mx + Vector(reach, reach, 0)) < 1 then return false end
    end
    if i % 10 == 0 then
      nseen = nseen + 1
      if not util.TraceLine({start = o, endpos = aim, mask = MASK_OPAQUE, filter = LocalPlayer()}).Hit then seen = seen + 1 end
    end
    prev = o
  end
  return seen >= 0.6 * nseen
end

local PATHS = {"orbit", "orbit", "pan", "dolly", "strafe", "strafe_track", "crane", "shake"}

-- a camera path family: (pathfn(u, E) -> origin, angles, fov), initial extent E0, max extent
local function makePath(kind, aim, t)
  local sc = t.scale or 1
  local fov0 = rnd(50, 95)
  local fov1 = (math.random() < 0.2) and math.Clamp(fov0 * rnd(0.55, 1.6), 30, 110) or fov0
  local rollOn = math.random() < 0.2
  local r0, rA, rk = rnd(-6, 6), rnd(2, 15), rnd(0.3, 1.5)
  local smooth = math.random() < 0.5
  local function ease(u) return smooth and u * u * (3 - 2 * u) or u end
  local function finish(o, a, u)
    a = Angle(a.p, a.y, rollOn and (r0 + rA * math.sin(2 * math.pi * rk * u)) or 0)
    return o, a, Lerp(ease(u), fov0, fov1)
  end
  -- a start position looking at aim (the shots' placement rule)
  local function startPos()
    local dist = rnd(40, 450) * sc
    local dir = Angle(-rnd(-10, 40), t.yaw + rnd(-180, 180), 0):Forward()
    local tr = util.TraceLine({start = aim, endpos = aim + dir * dist, mask = MASK_OPAQUE, filter = LocalPlayer()})
    local o = tr.Hit and (tr.HitPos - dir * 16) or (aim + dir * dist)
    local a = (aim - o):Angle()
    a.p = a.p + rnd(-8, 8); a.y = a.y + rnd(-15, 15)
    return o, a, o:Distance(aim)
  end
  if kind == "orbit" then
    local R = rnd(35, 330) * sc
    local el0 = rnd(-5, 35); local el1 = math.Clamp(el0 + rnd(-20, 20), -10, 60)
    local az0, sg = rnd(-180, 180), (math.random() < 0.5) and -1 or 1
    local off = Vector(rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)) * 0.1 * R
    return function(u, E)
      local s = ease(u)
      local o = aim + Angle(-Lerp(s, el0, el1), az0 + sg * E * s, 0):Forward() * R
      return finish(o, (aim + off - o):Angle(), u)
    end, 20, 330
  end
  local o0, a0, dist = startPos()
  if kind == "pan" then
    local sy, pA = (math.random() < 0.5) and -1 or 1, rnd(-0.3, 0.3)
    return function(u, E)
      local s = ease(u)
      return finish(o0, Angle(a0.p + pA * E * s, a0.y + sy * E * s, 0), u)
    end, 15, 300
  elseif kind == "dolly" then
    local inward = math.random() < 0.5 and dist > 80
    local d = (aim - o0):GetNormalized() * (inward and 1 or -1)
    local track = math.random() < 0.6
    return function(u, E)
      local o = o0 + d * (E * ease(u))
      return finish(o, track and (aim - o):Angle() or a0, u)
    end, 20, inward and math.max(dist - 30, 1) or 700
  elseif kind == "strafe" or kind == "strafe_track" then
    local r = a0:Right(); r.z = 0; r:Normalize()
    local sg = (math.random() < 0.5) and -1 or 1
    return function(u, E)
      local o = o0 + r * (sg * E * (ease(u) - 0.5))
      return finish(o, kind == "strafe_track" and (aim - o):Angle() or a0, u)
    end, 30, 900
  elseif kind == "crane" then
    local sg = (math.random() < 0.5) and -1 or 1
    return function(u, E)
      local o = o0 + Vector(0, 0, sg * E * (ease(u) - 0.5))
      return finish(o, (aim - o):Angle(), u)
    end, 20, 300
  end
  -- shake: hand-held style wobble (sum of sines with a whole number of periods per clip)
  local ph, fq = {}, {}
  for j = 1, 6 do ph[j] = rnd(0, 2 * math.pi); fq[j] = math.random(1, 5) end
  return function(u, E)
    local function w(j) return math.sin(2 * math.pi * fq[j] * u + ph[j]) end
    local o = o0 + Vector(w(1), w(2), w(3)) * E
    return finish(o, Angle(a0.p + w(4) * E * 0.25, a0.y + w(5) * E * 0.4, 0), u)
  end, 1, 30
end

-- choose a path kind, length and extent so the fastest point moves ~target px/frame
local function planClip()
  local t = cur[1]
  local centroid = Vector(0, 0, 0)
  for _, c in ipairs(cur) do centroid = centroid + c.e:GetPos() end
  centroid = centroid / #cur
  local aim = ((math.random() < 0.5) and t.e:GetPos() or centroid) + Vector(0, 0, rnd(20, 60) * (t.scale or 1))
  for _ = 1, 10 do
    local kind = pick(PATHS)
    local N = math.random(60, 150)
    local r = math.random()
    local target = r < 0.3 and rnd(0.3, 3) or r < 0.7 and rnd(3, 15) or rnd(15, 40)
    local fn, E, Emax = makePath(kind, aim, t)
    local function at(e) return function(u) return fn(u, e) end end
    local pts, dmed, skyf = motionPoints(at(E))
    if dmed > 30 and skyf < 0.7 then
      local m
      for _ = 1, 4 do
        m = maxMotion(at(E), pts, N)
        if m <= 0 then break end
        if m <= 42 and m >= 0.6 * target and m <= 1.4 * target then break end
        E = math.min(E * target / m, Emax)
      end
      m = maxMotion(at(E), pts, N)
      if m > 0 and m <= 45 and pathClear(at(E), N, aim) then
        local path = at(E)
        return {path = path, N = N, kind = kind, E = E, target = target, measured = m,
          fov0 = select(3, path(0)), fov1 = select(3, path(1)), roll = select(2, path(0.5)).r ~= 0}
      end
    end
  end
  return nil
end

local function clipRecord()
  local ms = {}
  for ci, c in ipairs(cur) do
    if IsValid(c.e) then
      ms[#ms + 1] = {id = ci, mdl = c.mdl, item = c.item, split = c.split, kind = c.kind, seq = c.seq,
        animated = c.anim or false, walking = c.wdir ~= nil, scale = math.Round(c.scale or 1, 3), bone = c.bone,
        stylized_model = c.stylized_model}
    end
  end
  return util.TableToJSON({k = clip.k, map = game.GetMap(), group = cur.group, path = clip.kind, N = clip.N, W = clip.W,
    f0 = clip.f0, extent = clip.E, target_px = clip.target, measured_px = clip.measured, fov0 = clip.fov0,
    fov1 = clip.fov1, roll = clip.roll, animated = cur.animated, models = ms, light = dl and true or false,
    w = ScrW(), h = ScrH(), znear = cfg.znear, zfar = cfg.zfar, barcode = {BC.x, BC.y, BC.n * BC.cell, BC.cell},
    t = SysTime()})
end

-- the clip-mode state machine (called from Think instead of the shot states)
local function clipThink(now)
  if st == "build" then
    if nclip >= (cfg.clips or 20) or now - t0 > (cfg.max_s or 900) then
      clip = nil; clearScene(); trig(false); flushPoses(); writeState("done"); st = "done"; return
    end
    if #floor > 20 and math.random() < 0.1 then explore(40) end
    if not buildScene() then dbg.build_fail = dbg.build_fail + 1; return end
    cur.animated = math.random() < (cfg.anim_frac or 0)
    for _, c in ipairs(cur) do
      if cur.animated and c.kind == "pose" and math.random() < 0.85 then startAnim(c) end
    end
    f0 = FrameNumber(); tWait = now; st = "placed"
    return
  end
  if st == "placed" then
    if frames() < 3 or now - tWait < 0.1 then return end
    for _, c in ipairs(cur) do
      if c.anim then c.e:SetCycle(c.c0); c.e:InvalidateBoneCache(); c.e:SetupBones() end
      fixFeet(c)
      if c.anim then c.p0 = c.e:GetPos() end
    end
    local p = planClip()
    if not p then dbg.cam_fail = dbg.cam_fail + 1; clipFail = clipFail + 1; clearScene(); st = "build"; return end
    nclip = nclip + 1
    p.k = nclip; p.W = cfg.clip_warmup or 8; p.tail = 2
    clip = p
    net.Start("refrakt_pos"); net.WriteVector(p.path(0.5) - Vector(0, 0, 64)); net.SendToServer()
    st = "run"
    return
  end
  if st == "run" then
    clipStep()
    if clip.recorded then
      file.Append(DIR .. "clips.txt", clipRecord() .. "\n")
      writeState(tostring(clip.k))
      tShot = now; st = "wait"
    end
    return
  end
  if st == "wait" then
    local a = tonumber(file.Read(DIR .. "ack.txt", "DATA") or "")
    if a == clip.k or now - tShot > (cfg.ack_timeout or 30) then clip = nil; st = "build" end
  end
end

hook.Add("PreRender", "refrakt", function() if clip then clipStep() end end)
hook.Add("PostRender", "refrakt", drawBarcode)
hook.Add("DrawOverlay", "refrakt", drawBarcode)

-- ------------------------------------------------------------------ hooks
hook.Add("CalcView", "refrakt", function()
  if clip then clipStep() end
  if not view then return end
  return {origin = view.origin, angles = view.angles, fov = view.fov, znear = cfg.znear, zfar = cfg.zfar, drawviewer = false}
end)
hook.Add("PreDrawViewModel", "refrakt", function() return true end)
hook.Add("HUDShouldDraw", "refrakt", function() return false end)

local lastVgui = 0
hook.Add("Think", "refrakt", function()
  local now = SysTime()
  -- 2-D panels some maps / addons open on screen (HTML windows, e.g. a "404" browser page): screen overlays
  -- over the 3-D view with no depth. Remove them.
  if now - lastVgui > 1 then
    lastVgui = now
    local wp = vgui.GetWorldPanel()
    for _, p in ipairs(IsValid(wp) and wp:GetChildren() or {}) do
      if IsValid(p) and p:IsVisible() and p:GetWide() > 64 and p:GetTall() > 64 then
        dbg.vgui = (dbg.vgui or 0) + 1; p:Remove()
      end
    end
  end
  if now - dbg.tlast > 10 and st ~= "boot" then
    dbg.tlast = now
    local line = string.format("[refrakt] st=%s k=%d frames=%d floor=%d cur=%d spawned=%d invalid=%d build_fail=%d cam_fail=%d vis_fail=%d flush=%d rt_skip=%d studio=%d studio_rej=%d small=%d angle_fail=%d tpose=%d fg_blob=%d studio_frame=%d clip=%d lineups=%d lview_fail=%d lineup_fail=%d void=%d void_rej=%d void_why=%s vgui=%d",
      st, k, frames(), #floor, #cur, dbg.spawned, dbg.invalid, dbg.build_fail, dbg.cam_fail, dbg.vis_fail or 0, dbg.flush or 0, dbg.rtskip or 0, dbg.studio or 0, dbg.studio_rej or 0, dbg.small or 0, dbg.angle_fail or 0, dbg.tpose or 0, dbg.fg_blob or 0, dbg.studio_frame or 0, dbg.clip or 0, lineupN, dbg.lview_fail or 0, dbg.lineup_fail or 0, dbg.void or 0, dbg.void_rej or 0, tostring(dbg.void_why or "-"), dbg.vgui or 0)
    print(line)
    file.Write(DIR .. "status.txt", line)
  end
  if dl then
    local d = DynamicLight(4242)
    if d then
      d.pos = dl.pos; d.r = dl.r; d.g = dl.g; d.b = dl.b; d.brightness = dl.bright; d.size = dl.size
      d.decay = 0; d.dietime = CurTime() + 1
    end
  end
  if st == "boot" then
    if not IsValid(LocalPlayer()) or now - t0 < 4 then return end
    cfg = util.JSONToTable(file.Read(DIR .. "cfg.txt", "DATA") or "") or {}
    models = util.JSONToTable(file.Read(DIR .. "models.txt", "DATA") or "") or {}
    cfg.znear = cfg.znear or 2; cfg.zfar = cfg.zfar or 40000
    math.randomseed(cfg.seed or os.time())
    depthFix = cfg.depth_fix ~= false
    flushOn = cfg.flush == true -- measured: no effect once the extra views are off (kept for tests)
    if cfg.survey then st = "survey"; return end
    if cfg.mode == "clip" then
      cfg.ragdoll_frac = 0
      trig(false)
      RunConsoleCommand("fps_max", tostring(cfg.clip_fps or 30))
    end
    for _, c in ipairs({"cl_drawhud 0", "r_drawviewmodel 0", "cl_showhints 0", "gmod_drawhelp 0", "hud_draw_fixed_reticle 0",
      "cl_drawownshadow 0", "con_notifytime 0"}) do
      LocalPlayer():ConCommand(c)
    end
    floor = {}
    local p = floorBelow(LocalPlayer():GetPos() + Vector(0, 0, 40)) or LocalPlayer():GetPos()
    floor[1] = p
    for _, m in ipairs(models) do nsets = math.max(nsets, m.rset or 1) end
    spotR = cfg.spot_min or 220
    net.Start("refrakt_seeds"); net.SendToServer()
    st = "explore"; tWait = now
    print("[refrakt] cfg", cfg.shots, #models, "models")
    for _, cv in ipairs({"cl_drawmonitors", "r_waterdrawreflection", "r_waterdrawrefraction", "r_3dsky"}) do
      local c = GetConVar(cv)
      print("[refrakt] convar", cv, c and c:GetString() or "missing")
    end
    return
  end
  if st == "survey" then -- material flags of every listed model, no shots
    for _ = 1, 8 do
      sv_i = sv_i + 1
      local m = models[sv_i]
      if not m then writeState("done"); st = "done"; return end
      local rec = {mdl = m.mdl, item = m.item, exists = file.Exists(m.mdl, "GAME")}
      if rec.exists then
        util.PrecacheModel(m.mdl)
        local e = ClientsideModel(m.mdl, RENDERGROUP_OPAQUE)
        if IsValid(e) then
          local list = modelMats(e)
          rec.loaded = e:GetModel() == m.mdl
          rec.mats = {}
          for _, mi in ipairs(list) do
            rec.mats[#rec.mats + 1] = {name = mi.name, shader = mi.shader, tr = mi.tr, add = mi.add, at = mi.at,
              nc = mi.nc, iz = mi.iz, alpha = mi.alpha, nodepth = mi.nodepth, err = mi.err}
          end
          e:Remove()
        end
      end
      file.Append(DIR .. "survey.txt", util.TableToJSON(rec) .. "\n")
    end
    return
  end
  if st == "explore" then
    fixMapProps()
    if seeds and not seedsIn then
      seedsIn = true
      local n0 = #floor
      for _, v in ipairs(seeds) do
        local f = floorBelow(v + Vector(0, 0, 40))
        if f then addFloor(f) end
      end
      print("[refrakt] seeds", #seeds, "nav areas", navAreas, "new floor", #floor - n0)
    end
    explore(150)
    if now - tWait > (cfg.explore_s or 20) then
      -- playable size: occupied 384-u cells (x, y, z/192) -> shots of this load (big maps get more)
      local cells = {}
      cellsN = 0
      for _, f in ipairs(floor) do
        local key = math.floor(f.x / 384) .. "," .. math.floor(f.y / 384) .. "," .. math.floor(f.z / 192)
        if not cells[key] then cells[key] = true; cellsN = cellsN + 1 end
      end
      target = math.Clamp(math.floor(cellsN * (cfg.shots_per_cell or 3)), cfg.min_shots or 200, cfg.shots or 100)
      if cfg.size_scale == false then target = cfg.shots or 100 end
      print("[refrakt] floor points", #floor, "cells", cellsN, "target shots", target, "model sets", nsets)
      file.Write(DIR .. "floor.txt", string.format("%d %d %d %d", #floor, cellsN, target, navAreas))
      st = "build"
    end
    return
  end
  if cfg.mode == "clip" then clipThink(now); return end
  if st == "build" then
    local function stats(tag)
      local line = string.format("%s round=%d k=%d models=%d lua_kb=%d ents=%d floor=%d spotR=%d used=%d",
        tag, rnd_i, k, nMdl, collectgarbage("count"), #ents.GetAll(), #floor, spotR, #used)
      print("[refrakt] " .. line)
      file.Append(DIR .. "load_stats.txt", line .. "\n")
    end
    if k >= target or now - t0 > (cfg.max_s or 900) or endReason then
      clearScene(); stats("end " .. (endReason or (k >= target and "target" or "time")))
      writeState("done"); st = "done"; return
    end
    if rshots >= (cfg.round_shots or 120) then -- next round: new model set, clean slate
      clearScene()
      for _, e in ipairs(ents.FindByClass("class C_ClientRagdoll")) do if IsValid(e) then e:Remove() end end
      collectgarbage("collect")
      stats("round")
      rnd_i, rshots = rnd_i + 1, 0
      -- Source limits: model precache table (4096 incl. the map's), client entities, Lua heap
      if nMdl > (cfg.max_models or 1500) then endReason = "precache" end
      if collectgarbage("count") > (cfg.max_lua_kb or 1500000) then endReason = "lua_mem" end
      if #ents.GetAll() > (cfg.max_ents or 6000) then endReason = "ents" end
      if endReason then return end
    end
    if cfg.ab and abPending then -- A/B test: same scene and camera again, now with the depth pass on
      abPending = false
      depthFix = true; flushOn = true; cur.ab = "B"; k = k + 1
      f0 = FrameNumber(); tWait = now; st = "settle"
      return
    end
    if #floor > 20 and math.random() < 0.1 then explore(40) end
    if math.random() < 0.1 then fixMapProps() end
    k = k + 1
    if not buildScene() then k = k - 1; dbg.build_fail = dbg.build_fail + 1; return end
    if cfg.ab then depthFix = false; flushOn = false; cur.ab = "A"; abPending = true end
    if cfg.alt then flushOn = (k % 2 == 0) end -- A/B of the flush only (depth pass stays on)
    f0 = FrameNumber(); tWait = now; st = "placed"
    return
  end
  if st == "placed" then
    local settle = (cur[1] and cur[1].kind == "ragdoll") and 2.0 or 0.1
    if frames() < 3 or now - tWait < settle then return end
    for _, c in ipairs(cur) do
      fixFeet(c)
      if c.kind == "ragdoll" and IsValid(c.e) then -- freeze: a sliding ragdoll left the frame before capture
        for i = 0, c.e:GetPhysicsObjectCount() - 1 do
          local ph = c.e:GetPhysicsObjectNum(i)
          if IsValid(ph) then ph:EnableMotion(false); ph:Sleep() end
        end
      end
    end
    if cur.lineup then
      if not nextLineupView() then
        dbg.cam_fail = dbg.cam_fail + 1; clearScene(); st = "build"; k = k - 1; abPending = false; return
      end
    else
      if not placeCamera() then
        if cur.studioWant then pendingTries = pendingTries + 1; if pendingTries <= 6 then pendingKind = "studio" end end; if cur.voidWant then pendingTries = pendingTries + 1; if pendingTries <= 6 then pendingKind = "void" end end; 
        dbg.cam_fail = dbg.cam_fail + 1; clearScene(); st = "build"; k = k - 1; abPending = false; return
      end
      if cur.studioWant and not buildStudio() then -- no map shot in place of a failed studio: retry a studio
        if cur.studioWant then pendingTries = pendingTries + 1; if pendingTries <= 6 then pendingKind = "studio" end end; 
        clearScene(); st = "build"; k = k - 1; abPending = false; return
      end
      if cur.voidWant and not buildVoid() then
        if cur.voidWant then pendingTries = pendingTries + 1; if pendingTries <= 6 then pendingKind = "void" end end; 
        dbg.cam_fail = dbg.cam_fail + 1; clearScene(); st = "build"; k = k - 1; abPending = false; return
      end
      if cur.studioWant or cur.voidWant then pendingTries = 0 end
    end
    net.Start("refrakt_pos"); net.WriteVector(view.origin - Vector(0, 0, 64)); net.SendToServer()
    f0 = FrameNumber(); tWait = now; st = "settle"
    return
  end
  if st == "settle" then
    if frames() < 8 or now - tWait < 0.25 then return end
    file.Append(DIR .. "shots.txt", shotRecord() .. "\n")
    rshots = rshots + 1
    writeState(tostring(k))
    tShot = now; st = "wait"
    return
  end
  if st == "wait" then
    local a = tonumber(file.Read(DIR .. "ack.txt", "DATA") or "")
    if a == k or now - tShot > (cfg.ack_timeout or 8) then
      st = "build"
      if cur.lineup and nextLineupView() then -- same lineup, next view
        k = k + 1
        net.Start("refrakt_pos"); net.WriteVector(view.origin - Vector(0, 0, 64)); net.SendToServer()
        f0 = FrameNumber(); tWait = now; st = "settle"
      end
    end
    return
  end
end)
