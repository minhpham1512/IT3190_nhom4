# s44 – Ví dụ định tính (test, top-10)

Chọn ngẫu nhiên (seed 42) một user mỗi nhóm trong số user có ≥ 2 game đã mở ở test; không chọn theo việc mô hình đoán trúng.
✓ = game có trong test của user (đáp án, chấm "tất cả game"); ▶ = đáp án và user đã mở game đó.

## User ít game (≤ 10 game đã biết): `76561198037266915`

**Thư viện đã biết** (9 game, xếp theo giờ chơi, hiện tối đa 15):

- Call of Duty: Black Ops – 54,6 giờ
- Warframe – 2,5 giờ
- TrackMania Nations Forever – 1,0 giờ
- Tom Clancy's Ghost Recon Phantoms - NA – 0,7 giờ
- No More Room in Hell – 0,3 giờ
- RaceRoom Racing Experience  – 0,2 giờ
- Dungeon Siege III – 0,2 giờ
- Survarium – 0,1 giờ
- theHunter – 0,1 giờ

**Đáp án test** (2 game, 2 đã mở): Call of Duty: Black Ops - Multiplayer, FreeStyle2: Street Basketball

| Hạng | Most Popular | User-KNN | Reranker |
|---|---|---|---|
| 1 | Counter-Strike: Global Offensive | Call of Duty: Black Ops - Multiplayer ▶ | Call of Duty: Black Ops - Multiplayer ▶ |
| 2 | Garry's Mod | Unturned | Unturned |
| 3 | Unturned | Left 4 Dead 2 | Heroes & Generals |
| 4 | Left 4 Dead 2 | Garry's Mod | Garry's Mod |
| 5 | Terraria | Counter-Strike: Global Offensive | Call of Duty: Modern Warfare 2 |
| 6 | Portal 2 | Heroes & Generals | Robocraft |
| 7 | Counter-Strike: Source | Robocraft | Warface |
| 8 | PAYDAY 2 | PlanetSide 2 | Aftermath |
| 9 | The Elder Scrolls V: Skyrim | Loadout | War Thunder |
| 10 | Robocraft | War Thunder | Left 4 Dead 2 |
| **Trúng** | **0/10** | **1/10** | **1/10** |

## User số game trung bình (11–50 game đã biết): `TaTayTaylor`

**Thư viện đã biết** (14 game, xếp theo giờ chơi, hiện tối đa 15):

- Call of Duty: Modern Warfare 3 - Multiplayer – 78,0 giờ
- Call of Duty: Modern Warfare 3 – 59,5 giờ
- Call of Duty: Black Ops - Multiplayer – 23,1 giờ
- Call of Duty: Black Ops – 12,3 giờ
- The Forest – 12,0 giờ
- SMITE – 10,4 giờ
- H1Z1: Just Survive – 6,3 giờ
- APB Reloaded – 2,1 giờ
- FINAL FANTASY XIII – 1,7 giờ
- Counter-Strike: Source – 0,6 giờ
- Tom Clancy's Ghost Recon Phantoms - NA – 0,4 giờ
- Counter-Strike – chưa chơi
- Counter-Strike: Condition Zero – chưa chơi
- Counter-Strike Nexon: Zombies – chưa chơi

**Đáp án test** (4 game, 2 đã mở): Counter-Strike: Condition Zero Deleted Scenes, Counter-Strike: Global Offensive, H1Z1: King of the Kill, Neverwinter

| Hạng | Most Popular | User-KNN | Reranker |
|---|---|---|---|
| 1 | Counter-Strike: Global Offensive ▶ | Call of Duty: Black Ops II - Multiplayer | Call of Duty: Black Ops II |
| 2 | Garry's Mod | Counter-Strike: Global Offensive ▶ | Call of Duty: Black Ops II - Multiplayer |
| 3 | Unturned | Call of Duty: Modern Warfare 2 - Multiplayer | Counter-Strike: Global Offensive ▶ |
| 4 | Left 4 Dead 2 | Call of Duty: Black Ops II | Call of Duty: Modern Warfare 2 - Multiplayer |
| 5 | Terraria | Call of Duty: Black Ops II - Zombies | Call of Duty: Black Ops II - Zombies |
| 6 | Warframe | Call of Duty: Modern Warfare 2 | Call of Duty: Modern Warfare 2 |
| 7 | Portal 2 | Left 4 Dead 2 | H1Z1: King of the Kill ▶ |
| 8 | PAYDAY 2 | Garry's Mod | Counter-Strike: Condition Zero Deleted Scenes ✓ |
| 9 | The Elder Scrolls V: Skyrim | Unturned | Unturned |
| 10 | Robocraft | Call of Duty: Ghosts - Multiplayer | Warface |
| **Trúng** | **1/10** | **1/10** | **3/10** |

## User nhiều game (51–200 game đã biết): `Reykr_Lygi`

**Thư viện đã biết** (133 game, xếp theo giờ chơi, hiện tối đa 15):

- Counter-Strike: Global Offensive – 1043,7 giờ
- Arma 3 – 240,2 giờ
- Squad – 221,9 giờ
- Sid Meier's Civilization V – 198,8 giờ
- PAYDAY 2 – 180,2 giờ
- Dark Souls: Prepare to Die Edition – 143,7 giờ
- War Thunder – 92,4 giờ
- PlanetSide 2 – 84,2 giờ
- DayZ – 75,5 giờ
- Risk of Rain – 68,5 giờ
- Arma 2: Operation Arrowhead – 48,4 giờ
- Killing Floor – 46,9 giờ
- Rocket League – 39,4 giờ
- XCOM: Enemy Unknown – 37,2 giờ
- Dead by Daylight – 37,2 giờ
- … và 118 game khác

**Đáp án test** (33 game, 27 đã mở): Audiosurf 2, Bastion, Borderlands, Call of Duty: Advanced Warfare, Counter-Strike: Source, Dead Island, Deus Ex: Invisible War, DiRT 3 Complete Edition, Dishonored, Dungeon of the Endless, FTL: Faster Than Light, Fallout 4, Fallout: New Vegas, Free To Play (Streaming), Half-Life 2: Deathmatch, Half-Life 2: Episode One, Heroes & Generals, Insurgency, Left 4 Dead 2, Might & Magic: Duel of Champions, Nether, Orcs Must Die! 2, PAYDAY: The Heist, Paladins, Path of Exile, Prison Architect, Rise of the Argonauts, Rust, Terraria, Torchlight II, Unturned, Warframe, Worms Armageddon

| Hạng | Most Popular | User-KNN | Reranker |
|---|---|---|---|
| 1 | Unturned ▶ | Rust ▶ | Rust ▶ |
| 2 | Left 4 Dead 2 ▶ | Terraria ▶ | Company of Heroes: Opposing Fronts |
| 3 | Terraria ▶ | Left 4 Dead 2 ▶ | Counter-Strike: Source ▶ |
| 4 | Warframe ▶ | Unturned ▶ | Insurgency ▶ |
| 5 | Portal 2 | Counter-Strike: Source ▶ | Unturned ▶ |
| 6 | Counter-Strike: Source ▶ | Warframe ▶ | Terraria ▶ |
| 7 | Robocraft | Fallout 4 ▶ | Left 4 Dead 2 ▶ |
| 8 | Heroes & Generals ▶ | Heroes & Generals ▶ | Free To Play (Streaming) ✓ |
| 9 | Just Cause 2 | Insurgency ▶ | Dead Island ▶ |
| 10 | Rust ▶ | Grand Theft Auto V | DARK SOULS III |
| **Trúng** | **7/10** | **9/10** | **8/10** |
