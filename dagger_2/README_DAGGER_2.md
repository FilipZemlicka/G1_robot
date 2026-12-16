# DAgger 2: rekurentní policy na skutečném G1

Nová samostatná pipeline je implementovaná. Spouštěj `python main.py` z této složky.
Ovládání, konfigurace, omezení a výsledky ověření jsou v [README_PIPELINE.md](README_PIPELINE.md).
Program startuje s vypnutým pohybem; režim a aktivaci vybíráš až v GUI.

Následuje archiv původní přípravy zdrojových kopií, před implementací pipeline.

---

# DAgger 2: příprava pro nasazení rekurentního studenta

Stav k 10. 11. 2026: pouze kopie existujících zdrojů a jejich dokumentace.
Nový spouštěč ani nový adaptér pro skutečného robota zatím nejsou implementované.
Obě zdrojové kopie RoboVerse zůstávají zachované. Modely v cílové složce se nemění.

## Obsah

- `config_run/dagger_recurrent/`: původní ResNet-18 + GRU, checkpoint formát,
  definice vstupů, testy, trainer a audity z `/home/student/G1/code/RoboVerse`.
  Inference potřebuje student_net.py, zpracování RGB a vlastní adaptér skutečných dat.
  Trainer, simulátorový loader a testy jsou přiložené jako reference; kompletní
  simulátorový/tréninkový stack se nekopíruje a není zde připravený k trénování.
- `config_run/student_vision.py`: přesný center crop a area resize z tréninku.
- `config_run/deploy_dagger_student_v1.py` a jeho závislosti v `dagger_vp/`,
  `deploy_dagger_separate_real.py`, `deploy_dagger_real_camera_sim.py`: dosavadní
  GUI, přepínače pohybu/chůze, limity rychlostí, virtuální prsty, kamera D455,
  telemetrie a nahrávání. Jde o základ pro úpravu, stále načítá starý VisionStudent!
- `robot_client/external_control_client.py`: samostatný klient WalkingArms s pasem.
- `reference/training/`: konfigurace, wrappery definující fyzikální akce,
  robotické limity a výchozí polohy, URDF a geometrie kamery. Soubory se neimportují
  jako kompletní MetaSim; URDF je zde pro rozměry a souřadné rámce bez meshů.
- `reference/server_v8/`: protokol receiveru, odesílač telemetrie a příslušné
  části PC serveru. Jsou to referenční kopie, ne nová instalace serveru.
- `TRANSFER_MANIFEST.json`: původní cesty a SHA-256 všech převzatých souborů.
- `MODEL_INSPECTION.json`: skutečná metadata modelu, normalizační buffery a výsledek
  offline kontroly načtení a jedné inference na syntetických vstupech.

Struktura `config_run/...` zachovává původní importy, inference nevyžaduje odkazy
na zdrojový RoboVerse. Ve starých launcherech se dosud vyskytují původní výchozí
cesty modelu/WalkingArms; ty se opraví až při implementaci nového spouštěče.
Starý `deployment_layout.json` je pouze referencí pro starý model: jeho historický
31prvkový joint slice ani rozlišení se NESMÍ převzít pro nový checkpoint.

## Nalezený model

`dagger_separate_l40_stable_v2_640x360/recurrent/student_model_interrupted_step_14190.pth`

Formát `chairman_recurrent_v2`, architektura v2, ResNet-18 s BatchNorm,
GRU s jednou vrstvou a 256 hodnotami paměti. Model byl načten striktně bez
chybějících/přebývajících vah a vykonal offline inferenci s 34 konečnými výstupy
plus pamětí [1,1,256]. Žádná síťová session ani příkaz robotovi se nespouštěly.
Checkpoint `.pth` stačí pro inference; `.training.pth`, demonstrace a teacher
nejsou pro nasazení nutné a zůstávají v původním umístění v dagger_2.

## Co musí následná implementace zajistit

1. **Loader a rozhraní modelu.** Načíst metadata, vytvořit RecurrentVisionStudent
   podle model_kwargs, striktně načíst student_state_dict a použít eval() +
   inference_mode(). Stávající load_student v checkpoint.py vyžaduje simulátor
   pro kontrolu prostředí; pro robota bude potřeba samostatná validace metadata.
2. **RGB 640 × 360.** BGR z D455 převést na RGB, použít původní center crop na
   poměr stran a area resize. Vstup float RGB/255; ImageNet mean/std aplikuje model
   uvnitř. Zachovat připevnění/orientaci kamery a srovnat FOV s metadaty (90° H,
   58.715507° V). Splat a simulační scéna nejsou závislost reálné inference.
3. **Polohy a rychlosti všech 43 kloubů.** Přesné pořadí je metadata.joint_names:
   29 skutečných motorů (včetně všech nohou, pasu a obou zápěstí) a 14 prstových
   hodnot. Žádný historický slice obs[:,3:34]. q v rad, dq v rad/s, kalibrace
   názvů, znamének a offsetů podle skutečného robota.
4. **Virtuální prsty obou rukou.** Pokud hardware chybí, simulovat q i dq z
   posledních virtuálních cílů s definovanou rychlostí a limity. Není dostačující
   doplnit pouze pozice nebo pouze jednu ruku.
5. **IMU šest hodnot.** Gyro xyz v rad/s a jednotkový vektor gravitace vyjádřený
   v rámci imu_in_pelvis. Ověřit fyzický senzor, rámec, pořadí WXYZ, orientaci a
   znaménka; gyro nepřetáčet podruhé, pokud už je v tělesovém rámci. Accelerometer
   není přímá náhrada projektované jednotkové gravitace.
6. **Doplnění dekodéru telemetrie.** Odesílač g1_telemetry_udp_sender_v3.py již
   posílá motors[].q, motors[].dq a imu.quaternion_wxyz/gyroscope; PC SSE přenáší
   celý paket. Dosavadní dagger_vp/server_v8.py z něj ale vrací pouze q a čas.
   Je třeba zpřístupnit dq a IMU, validovat úplnost, konečnost a stáří. Živou
   dostupnost a frekvenci těchto polí ještě musíme ověřit na skutečném streamu.
7. **Paměť a předchozí akce.** Přenášet GRU hidden mezi kroky; při startu, změně
   session a přerušení dat definovat reset paměti i předchozí akce. Previous_actions
   má 34 fyzikálních hodnot a musí odpovídat skutečně aplikované akci po ořezu,
   limiterech, kolizním filtru a vypnutí chůze, včetně virtuálních prstů.
8. **Normalizace.** Použít uložené image_mean/std a proprio_mean/std z checkpointu;
   nenormalizovat znovu před modelem. Trénink zde škáluje dq /20 a gyro /4 uvnitř
   modelu; přesné buffery jsou v MODEL_INSPECTION.json.
9. **Výstup 34 akcí.** Pořadí metadata.action_names: pas 3, levá paže 7, pravá
   paže 7, levé prsty 7, pravé prsty 7, směr chůze 3. Horní klouby jsou absolutní
   cíle v rad, poslední tři hodnoty fyzikální vx/vy/yaw_rate. WalkingArms očekává
   normalizované rychlosti: převést podle aktivních limitů serveru. Na hardware
   posílat 17 kloubů; prsty zpracovat virtuálně. Nohy pouze číst, chůzi řeší server.
10. **Časování a GUI.** Checkpoint uvádí control_dt=0.01 s (100 Hz). Změnu
    frekvence nelze u rekurentní sítě považovat za ekvivalentní. Změřit průchodnost
    inference 640×360 na cílovém GPU, periodu příkazů, stáří a frekvenci kamery a
    telemetrie. V této offline kontrole trval jeden syntetický CPU průchod přibližně
    0.11 s; nejde o benchmark robota. Zachovat nezávislé zapnutí pohybu/chůze,
    nastavitelné limity paží/pasu, náhled akcí a nahrávání vstupu na nové rozlišení.

## Prostředí a externí služby

Inference: Python, kompatibilní PyTorch + torchvision, NumPy a OpenCV.
Dosavadní GUI navíc používá PyYAML, Pillow a systémový Tkinter; FFV1 je potřeba
pro stávající bezztrátové nahrávání. Tréninkové nástroje mají další závislosti,
které nejsou pro skutečnou policy potřeba. Balíčky zde nejsou instalované ani
připnuté na odhadnuté verze.

Na robotovi/PC serveru musí nadále běžet existující server_v8, D455 stream,
telemetrie v3, receiver podporující pas a WalkingArms. Samostatný balík
nahrazuje závislost deploye na zdrojovém RoboVerse, nikoli tyto běžící služby.
Před implementací/testem na robotovi bude třeba potvrdit konfiguraci motorů,
reálné IMU a dostupnost dq, kamerovou geometrii, výkon cílového počítače a
ověřit návrat safe_targets pro kombinaci pasu/paží. Dosavadní kontrola byla offline.

V této fázi není příkaz pro spuštění nového checkpointu na robotovi: adaptér a
launcher budou implementovány v dagger_2 v dalším kroku.
