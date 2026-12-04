# Documentația variabilelor: SV Tagged DiJet Ntuples (LHCb Open Data, 2015)

## 1. Prezentare generală

### Ce conține setul de date

Fiecare intrare din arbore este un **eveniment de coliziune proton-proton** (√s = 13 TeV, LHCb, 2015) în care au fost reconstruite **două jeturi**, fiecare cu un **vertex secundar (SV)** etichetat de b-tagger-ul LHCb (`LoKi::BDTTag`). Evenimentele au trecut selecția `StrippingTaggedJetsJetPairLineExclusiveDiJet`.

### Sursa

**LHCb collaboration, „SV Tagged DiJet Ntuples 5970”, CERN Open Data Portal, DOI: [10.7483/OPENDATA.LHCB.C11J.UO8N](https://doi.org/10.7483/OPENDATA.LHCB.C11J.UO8N)** (recid 94007, publicat în 2026).

Descrierea oficială: *„Data from proton-proton (pp) collisions collected by the LHCb experiment filtered to produce ntuples for analyzing dijet events where the jets are tagged such that they contain a secondary vertex likely originating from a heavy flavor decay.”*

- „5970” este numărul cererii din *LHCb Open Data Ntupling Service*, nu un ID de înregistrare.
- Setul complet acoperă 2015, 2016 și 2017, ambele polarități. **Aici se folosește doar 2015.**
- Configurația producției (`dijets.py`, `dijets.yaml`, `info.yaml`) este cea publicată odată cu înregistrarea.

| Fișier | Înregistrare | Polaritate magnet | Stripping | Mărime | Intrări |
|---|---|---|---|---|---|
| `2015/Magnet Down/00394032_00000001_1.dvntuple.root` | [94008](https://opendata.cern.ch/record/94008) | Down (`Polarity = -1`) | 24r2 | 3,36 GB | 1.268.362 |
| `2015/Magnet Up/00394031_00000001_1.dvntuple.root` | [94009](https://opendata.cern.ch/record/94009) | Up (`Polarity = +1`) | 24r2 | 2,58 GB | 976.202 |

Mărimile fișierelor locale coincid la byte cu cele publicate.

Fiecare fișier ROOT conține doi arbori:

| Arbore | Conținut |
|---|---|
| `dijets/DecayTree` | datele propriu-zise: **350 de ramuri**, o intrare per eveniment |
| `GetIntegratedLuminosity/LumiTuple` | luminozitatea integrată pe bucăți de date (vezi [secțiunea 6](#6-arborele-de-luminozitate-lumituple)) |

### Structura de denumire

Lanțul reconstruit este descris în configurație ca `H_10 -> CELLjet CELLjet_0`:

| Prefix | Obiect | Nr. ramuri |
|---|---|---|
| *(fără prefix)* | informații despre eveniment | 13 |
| `H_10_` | **sistemul dijet**: pseudo-particula formată din cele două jeturi | 33 |
| `CELLjet_` | **primul jet** | 152 |
| `CELLjet_0_` | **al doilea jet**, cu exact aceleași 152 de ramuri ca primul | 152 |

> **Atenție:** `CELLjet` și `CELLjet_0` **nu sunt ordonate după pT**. Primul jet nu este neapărat cel mai energetic; pentru leading/subleading trebuie reordonate (vezi `viz.load`).

Mai jos, ramurile jetului sunt documentate o singură dată, cu prefixul `CELLjet_`. Pentru al doilea jet se înlocuiește cu `CELLjet_0_`.

### Unități și convenții

| Mărime | Unitate |
|---|---|
| energie, impuls, masă | **MeV** (respectiv MeV/c, MeV/c²) |
| poziții, distanțe | **mm** |
| unghiuri | rad |
| matrice de covarianță | mm² |
| `BDTTag_tau` (distanță de zbor / impuls) | mm/GeV |
| luminozitate | pb⁻¹ |

Sistemul de coordonate LHCb: axa **z** de-a lungul fasciculului (spre spectrometru), **y** vertical, **x** orizontal. Punctul de interacție este în jurul lui z ≈ 0.

### Tipuri de ramuri

| Tip | Ce înseamnă |
|---|---|
| `double`, `int32_t`, … | un singur număr per eveniment |
| `float[3][3]` | matrice de covarianță 3×3 per eveniment |
| `float[]` (**jagged**) | listă de lungime variabilă per eveniment (un element per SV sau per constituent) |

### Valori speciale

| Valoare | Semnificație |
|---|---|
| `-1000` | „nu se aplică”. Apare la constituenți: particulele neutre nu au informații de traiectorie sau PID, iar cele încărcate nu au informații de calorimetru |
| `-1` | la `CELLjet_IP_OWNPV` / `IPCHI2_OWNPV`: nu s-a calculat, pentru că vertexul jetului coincide cu PV-ul propriu (~59% din cazuri) |
| `NaN` | la `*_DIRA_*`: nedefinit când distanța de zbor este 0 |

### Coloana „Valori tipice”

Valorile sunt **min / mediană / max** pe un eșantion de 20.000 de evenimente Magnet Down, în unitățile din ntuple. Sunt orientative.

---

## 2. Variabile de eveniment (13)

Produse de `TupleToolEventInfo`. Descriu evenimentul ca întreg, nu particulele.

| Ramură | Tip | Ce măsoară | Valori tipice |
|---|---|---|---|
| `nCandidate` | uint32 | indexul candidatului dijet în eveniment (pornind de la 0) | mereu 0 |
| `totCandidates` | uint64 | numărul total de candidați dijet din eveniment | mereu 1 |
| `EventInSequence` | uint64 | poziția evenimentului în fișierul de intrare procesat | 1 … 3168 |
| `runNumber` | uint32 | numărul run-ului: o perioadă continuă de luare a datelor (de ordinul unei ore) | 162247 … 167136 |
| `eventNumber` | uint64 | identificatorul evenimentului în run. Perechea (`runNumber`, `eventNumber`) identifică unic evenimentul | — |
| `BCID` | uint32 | *Bunch Crossing ID*: care dintre cele ~3564 de poziții de pachete din LHC a produs coliziunea | 39 … 3243 |
| `BCType` | int32 | tipul încrucișării: 3 = ambele fascicule prezente (beam-beam) | mereu 3 |
| `OdinTCK` | uint32 | *Trigger Configuration Key* înregistrat de sistemul ODIN: identifică setul de praguri de trigger folosit | 5 valori distincte |
| `L0DUTCK` | uint32 | TCK-ul triggerului hardware de nivel 0 (L0) | 4 valori distincte |
| `HLT1TCK` | uint32 | TCK-ul triggerului software HLT1 | identic cu `OdinTCK` |
| `HLT2TCK` | uint32 | TCK-ul triggerului software HLT2 | identic cu `OdinTCK` |
| `GpsTime` | uint64 | momentul evenimentului, în µs de la epoca Unix (1 ian. 1970) | ~1,44·10¹⁵ (septembrie 2015) |
| `Polarity` | int16 | polaritatea magnetului dipol: −1 = Down, +1 = Up | constant per fișier |

---

## 3. Sistemul dijet: `H_10_*` (33)

`H_10` este o pseudo-particulă construită din cele două jeturi. Codul PDG 25 este doar o etichetă tehnică pentru un obiect compus, **nu** indică un boson Higgs. Ramurile vin de la `TupleToolGeometry` și `TupleToolKinematic`.

### 3.1 Vertexul dijet (`ENDVERTEX`)

Vertexul obținut prin fitarea împreună a celor două jeturi.

| Ramură | Tip | Ce măsoară | Valori tipice |
|---|---|---|---|
| `H_10_ENDVERTEX_X` | double | poziția x a vertexului dijet [mm] | 0,64 / 0,79 / 0,99 |
| `H_10_ENDVERTEX_Y` | double | poziția y [mm] | −0,06 / 0,09 / 0,24 |
| `H_10_ENDVERTEX_Z` | double | poziția z de-a lungul fasciculului [mm] | −160 / 4,7 / 161 |
| `H_10_ENDVERTEX_XERR` | double | incertitudinea pe x [mm] | constantă (0,0047) |
| `H_10_ENDVERTEX_YERR` | double | incertitudinea pe y [mm] | constantă (0,0047) |
| `H_10_ENDVERTEX_ZERR` | double | incertitudinea pe z [mm] | constantă (0,0014) |
| `H_10_ENDVERTEX_CHI2` | double | χ² al fitului de vertex; valori mari = jeturi incompatibile cu un vertex comun | 3,8 / 79 / 2·10⁹ |
| `H_10_ENDVERTEX_NDOF` | int32 | numărul de grade de libertate al fitului | 13 / 177 / 633 |
| `H_10_ENDVERTEX_COV_` | float[3][3] | matricea de covarianță a poziției [mm²] | practic constantă |

### 3.2 Vertexul primar asociat (`OWNPV`)

Vertexul primar (PV) = punctul coliziunii proton-proton căruia i-a fost asociat dijetul. Un eveniment poate avea mai multe PV-uri (pile-up).

| Ramură | Tip | Ce măsoară | Valori tipice |
|---|---|---|---|
| `H_10_OWNPV_X`, `_Y`, `_Z` | double | poziția PV-ului [mm] | similar cu `ENDVERTEX` |
| `H_10_OWNPV_XERR`, `_YERR`, `_ZERR` | double | incertitudinile poziției PV [mm] | x, y ≈ 0,012; z ≈ 0,064 |
| `H_10_OWNPV_CHI2` | double | χ² al fitului PV | 0,15 / 28 / 148 |
| `H_10_OWNPV_NDOF` | int32 | grade de libertate ale fitului PV. Proporțional cu numărul de trasee care formează PV-ul | 5 / 63 / 315 |
| `H_10_OWNPV_COV_` | float[3][3] | covarianța poziției PV [mm²] | — |

### 3.3 Mărimi geometrice față de PV

| Ramură | Tip | Ce măsoară | Valori tipice |
|---|---|---|---|
| `H_10_IP_OWNPV` | double | **parametrul de impact**: distanța minimă dintre traiectoria dijetului și PV [mm] | 0 în ~59% din cazuri |
| `H_10_IPCHI2_OWNPV` | double | semnificația IP: cât de incompatibil este dijetul cu originea în PV (IP² / σ²) | — |
| `H_10_FD_OWNPV` | double | **distanța de zbor**: distanța dintre PV și vertexul dijet [mm] | 0 în ~59% din cazuri |
| `H_10_FDCHI2_OWNPV` | double | semnificația distanței de zbor | — |
| `H_10_DIRA_OWNPV` | double | cosinusul unghiului dintre impulsul dijetului și direcția PV → vertex | `NaN` când FD = 0 |

### 3.4 Cinematica dijetului

| Ramură | Tip | Ce măsoară | Valori tipice |
|---|---|---|---|
| `H_10_P` | double | impulsul total \|p\| [MeV] | 1,7·10⁵ / 6,1·10⁵ / 5,8·10⁶ |
| `H_10_PT` | double | impulsul transvers față de fascicul [MeV]. Mic când jeturile sunt „spate în spate” | 50 / 1,3·10⁴ / 4,9·10⁵ |
| `H_10_PE` | double | energia [MeV] | — |
| `H_10_PX`, `_PY`, `_PZ` | double | componentele impulsului [MeV] | pZ domină (detector înainte) |
| `H_10_M` | double | **masa invariantă a sistemului dijet** m_jj [MeV]. Variabila principală pentru căutări de rezonanțe (ex. Z → bb̄) | 3,6·10³ / 6,0·10⁴ / 5,4·10⁵ |
| `H_10_MM` | double | masa măsurată din fitul de vertex [MeV] | identică cu `H_10_M` |
| `H_10_MMERR` | double | incertitudinea pe masa măsurată [MeV] | 8 / 269 / 5285 |
| `H_10_ID` | int32 | cod de identificare a particulei (PDG) | mereu 25 |

---

## 4. Jeturile: `CELLjet_*` și `CELLjet_0_*` (152 fiecare)

Un **jet** = un „spray” colimat de particule produs de un quark sau gluon. Jeturile sunt reconstruite cu algoritmul anti-kT (R = 0,5) din obiecte *particle flow*. Prefixul `CELLjet` vine din denumirea internă a colecției de jeturi.

Subcategorii:
- 4.1 vertexul și geometria jetului
- 4.2 cinematica
- 4.3 **vertexul secundar și b-tagging-ul** (`BDTTag_*`)
- 4.4 proprietățile jetului: compoziție, calitate, pile-up
- 4.5 constituenții (listă per particulă)

### 4.1 Vertexul și geometria jetului

Produse de `TupleToolGeometry`.

| Ramură | Tip | Ce măsoară | Valori tipice |
|---|---|---|---|
| `CELLjet_ENDVERTEX_X`, `_Y`, `_Z` | double | vertexul din care pornește jetul [mm]. În ~59% din cazuri coincide cu `OWNPV` | — |
| `CELLjet_ENDVERTEX_XERR`, `_YERR`, `_ZERR` | double | incertitudinile acestui vertex [mm] | — |
| `CELLjet_ENDVERTEX_CHI2`, `_NDOF` | double / int32 | calitatea fitului vertexului jetului | — |
| `CELLjet_ENDVERTEX_COV_` | float[3][3] | covarianța poziției [mm²] | — |
| `CELLjet_OWNPV_X`, `_Y`, `_Z` | double | poziția PV-ului asociat jetului [mm] | — |
| `CELLjet_OWNPV_XERR`, `_YERR`, `_ZERR` | double | incertitudinile PV [mm] | — |
| `CELLjet_OWNPV_CHI2`, `_NDOF` | double / int32 | calitatea fitului PV | — |
| `CELLjet_OWNPV_COV_` | float[3][3] | covarianța PV [mm²] | — |
| `CELLjet_IP_OWNPV` | double | parametrul de impact al jetului față de PV [mm] | −1 în ~59% din cazuri |
| `CELLjet_IPCHI2_OWNPV` | double | semnificația IP | −1 în ~59% din cazuri |
| `CELLjet_FD_OWNPV` | double | distanța dintre vertexul jetului și PV [mm] | 0 în ~59% din cazuri |
| `CELLjet_FDCHI2_OWNPV` | double | semnificația distanței de mai sus | — |
| `CELLjet_DIRA_OWNPV` | double | cosinusul unghiului dintre direcția jetului și direcția PV → vertex | adesea `NaN` |
| `CELLjet_ORIVX_X`, `_Y`, `_Z` | double | **vertexul de origine** al jetului = vertexul dijet [mm] | identic cu `H_10_ENDVERTEX_*` |
| `CELLjet_ORIVX_XERR`, `_YERR`, `_ZERR`, `_CHI2`, `_NDOF`, `_COV_` | | incertitudini și calitatea fitului pentru vertexul de origine | identice cu `H_10_ENDVERTEX_*` |
| `CELLjet_FD_ORIVX` | double | distanța dintre vertexul de origine și vertexul jetului [mm] | > 0 doar în ~2% din cazuri |
| `CELLjet_FDCHI2_ORIVX` | double | semnificația distanței de mai sus | — |
| `CELLjet_DIRA_ORIVX` | double | cosinusul unghiului dintre jet și direcția origine → vertex | de obicei `NaN` |

> Pentru analiză, informația geometrică utilă despre aroma jetului este în **4.3 (`BDTTag_*`)**, nu aici. Ramurile de aici descriu vertexurile *primare*.

### 4.2 Cinematica jetului

Produse de `TupleToolKinematic` și `TupleToolJets`.

| Ramură | Tip | Ce măsoară | Valori tipice |
|---|---|---|---|
| `CELLjet_P` | double | impulsul total al jetului \|p\| [MeV] | 6,8·10⁴ / 2,7·10⁵ / 3,2·10⁶ |
| `CELLjet_PT` | double | **impulsul transvers** [MeV], după corecția de energie (vezi `JEC_Cor`). Selecția impune pT > 20 GeV | 2,0·10⁴ / 2,8·10⁴ / 3,4·10⁵ |
| `CELLjet_PE` | double | energia jetului [MeV] | — |
| `CELLjet_PX`, `_PY`, `_PZ` | double | componentele impulsului [MeV] | — |
| `CELLjet_M` | double | masa invariantă a jetului, din cvadri-impuls [MeV] | 1150 / 6588 / 7,4·10⁴ |
| `CELLjet_MM` | double | masa măsurată din constituenți [MeV] | 1088 / 6072 / 4,0·10⁴ |
| `CELLjet_MMERR` | double | incertitudinea pe `MM` [MeV] | — |
| `CELLjet_MLoKi` | double | masa calculată cu LoKi | **identică** cu `CELLjet_M` |
| `CELLjet_MMLoKi` | double | masa măsurată calculată cu LoKi | **identică** cu `CELLjet_MM` |
| `CELLjet_ID` | int32 | codul de particulă | mereu 98 (cod intern LHCb pentru jet) |
| `CELLjet_Eta` | double | **pseudorapiditatea** η = −ln tan(θ/2): unghiul polar față de fascicul. Acceptanța LHCb: 2 < η < 5 | 1,7 / 2,9 / 4,8 |
| `CELLjet_Phi` | double | **unghiul azimutal** φ în planul transvers [rad] | −π … π |

### 4.3 Vertexul secundar și b-tagging-ul: `CELLjet_BDTTag_*` (19)

Produse de `TupleToolJetTag` cu `LoKi::BDTTag`, tagger-ul LHCb descris în *JINST 10 (2015) P06013*.

**Ideea fizică:** hadronii cu quark b sau c zboară câțiva milimetri înainte să se dezintegreze. Dezintegrarea lor produce un **vertex secundar (SV)**, deplasat față de PV. Tagger-ul caută SV-uri în interiorul jetului și le caracterizează. Două BDT-uri (*Boosted Decision Trees*), antrenate pe jeturi simulate, dau apoi scoruri (nu probabilități) de asemănare cu jeturile b, c sau light.

Ramurile `float[]` sunt liste, cu un element per SV. **În acest set de date fiecare jet are exact un SV**, deci se poate lua primul element (`ak.firsts`).

**Tăieturile tagger-ului** (JINST 10 P06013, Sec. 3.1), confirmate de valorile extreme din date:

| Tăietură din articol | Ramura | Minim / maxim observat |
|---|---|---|
| fiecare vertex cu 2 trasee: 0,4 GeV < M < M(B⁰) | `BDTTag_m` | min = 400 MeV. Maximul depășește M(B⁰), pentru că vertexurile cu 2 trasee se contopesc după aplicarea tăieturii |
| m_cor > 0,6 GeV | `BDTTag_mCor` | min = 600 MeV |
| pT(SV) > 2 GeV | `BDTTag_pt` | min = 2000 MeV |
| ΔR(SV, jet) < 0,5 | `BDTTag_drSvrJet` | max = 0,5 |
| distanța de zbor / p < 1,5 mm/GeV | `BDTTag_tau` | max = 1,5 |

Cele 10 intrări ale BDT-urilor, în ordinea din articol: m, m_cor, `fdrMin`, `ptSvrJet`, `drSvrJet`, `nTrk`, `nTrkJet`, `absQSum`, `fdChi2`, `ipChi2Sum`. Corespondența dintre numele ramurilor și variabilele din articol este dedusă din definiții; articolul nu folosește numele ramurilor.

| Ramură | Tip | Ce măsoară | Valori tipice |
|---|---|---|---|
| `CELLjet_BDTTag_Tag` | double | jetul este etichetat (1) sau nu (0) | **mereu 1** (impus de selecție) |
| `CELLjet_BDTTag_NbTag` | int32 | numărul de SV-uri etichetate în jet | **mereu 1** |
| `CELLjet_BDTTag_fdrMin` | float[] | distanța de zbor **transversală** (în planul xy) a vertexului cu 2 trasee cel mai apropiat de PV, dintre cele care compun SV-ul [mm] (JINST 10 P06013, Sec. 3.1, intrarea 3) | 0,06 / 1,8 / 15 |
| `CELLjet_BDTTag_ptSvrJet` | float[] | raportul pT(SV) / pT(jet): ce fracție din impulsul jetului e purtată de SV. Mai mare pentru jeturi b | 0,02 / 0,37 / 26 |
| `CELLjet_BDTTag_nTrk` | float[] | **numărul de trasee din SV**. Hadronii b produc dezintegrări cu mai multe trasee | 2 / 3 / 11 |
| `CELLjet_BDTTag_nTrkJet` | float[] | numărul de trasee ale SV-ului cu ΔR < 0,5 față de axa jetului (JINST 10 P06013, Sec. 3.1, intrarea 7 a BDT-urilor). Tagger-ul permite cel mult un traseu în afara acestui con; în date, nTrk − nTrkJet ≤ 1 în ~98% din jeturi | 2 / 3 / 10 |
| `CELLjet_BDTTag_drSvrJet` | float[] | ΔR = √(Δη² + Δφ²) dintre direcția de zbor a SV-ului și axa jetului | 0 / 0,054 / 0,5 (tăiat la 0,5) |
| `CELLjet_BDTTag_absQSum` | float[] | \|Σ sarcini\| ale traseelor din SV | 0 / 1 / 6 |
| `CELLjet_BDTTag_m` | float[] | **masa invariantă a SV-ului** [MeV], din traseele lui | 400 / 1606 / 3,4·10⁴ |
| `CELLjet_BDTTag_mCor` | float[] | **masa corectată** m_cor = √(m² + p²sin²θ) + p·sinθ [MeV]: compensează particulele nedetectate (ex. neutrini), folosind unghiul θ dintre impulsul SV și direcția de zbor. **Cea mai discriminantă variabilă**: b ≈ 2–5 GeV, c < 2 GeV | 600 / 2596 / 1,7·10⁵ |
| `CELLjet_BDTTag_fdChi2` | float[] | **semnificația distanței de zbor** a SV-ului față de PV (χ²). Mare = vertex clar separat de PV | 32 / 1980 / 1,4·10⁷ |
| `CELLjet_BDTTag_ipChi2Sum` | float[] | Σ χ²_IP al traseelor din SV: cât de „deplasate” față de PV sunt traseele | 33 / 904 / 2,1·10⁵ |
| `CELLjet_BDTTag_bdt0` | float[] | **scorul BDT0: SV de aromă grea (b sau c) vs jet ușor (light)**. Spre +1 = b/c, spre −1 = light | −0,88 / 0,58 / 0,96 |
| `CELLjet_BDTTag_bdt1` | float[] | **scorul BDT1: b vs c**. Spre +1 = b, spre −1 = c | −0,77 / 0,40 / 0,98 |
| `CELLjet_BDTTag_pass` | float[] | SV-ul trece criteriile de calitate ale tagger-ului (1/0) | **mereu 1** |
| `CELLjet_BDTTag_tau` | float[] | distanța de zbor / impulsul SV-ului [mm/GeV]: un indicator al timpului de viață („a proxy for the hadron lifetime”, JINST 10 P06013, Sec. 3.1). Tagger-ul cere < 1,5 mm/GeV ca să elimine interacțiile cu materialul și dezintegrările stranii | 0,0006 / 0,20 / 1,5 (tăiat la 1,5) |
| `CELLjet_BDTTag_z` | float[] | poziția z a SV-ului [mm] | −148 / 33 / 200 |
| `CELLjet_BDTTag_pt` | float[] | impulsul transvers al SV-ului [MeV] | 2·10³ / 1,0·10⁴ / 8,6·10⁵ |
| `CELLjet_BDTTag_backwards` | float[] | SV-ul este *în spatele* PV-ului, față de direcția jetului (1/0) | **mereu 0** |

### 4.4 Proprietățile jetului: compoziție, calitate, pile-up

Produse de `TupleToolJets`, din informațiile *JetID* și *particle flow* atașate jetului.

#### Structura și calitatea jetului

| Ramură | Tip | Ce măsoară | Valori tipice |
|---|---|---|---|
| `CELLjet_NTrk` | double | numărul de **trasee încărcate** din jet | 1 / 6 / 22 |
| `CELLjet_N90` | double | numărul minim de constituenți care poartă 90% din pT-ul jetului. Mic = energie concentrată în puține particule | 2 / 4 / 13 |
| `CELLjet_MTF` | double | *Max Track Fraction*: fracția maximă din pT-ul jetului purtată de un singur traseu | 0,03 / 0,22 / 0,80 |
| `CELLjet_CPF` | double | *Charged pT Fraction*: fracția din pT purtată de particulele încărcate | 0,10 / 0,59 / 1 |
| `CELLjet_JetWidth` | double | lățimea jetului: distanța ΔR medie a constituenților față de axă, ponderată cu pT. Jeturile de gluon sunt mai late decât cele de quark | 0,02 / 0,16 / 0,36 |
| `CELLjet_NHasPVInfo` | double | numărul de trasee care au informație de asociere la un PV | 2 / 7 / 23 |
| `CELLjet_NIPChi2Inf4` | double | numărul de trasee cu χ²_IP < 4, adică trasee **prompte**, compatibile cu originea în PV | 0 / 2 / 16 |
| `CELLjet_NSatCells` | double | celule de calorimetru saturate | **mereu 0** |
| `CELLjet_NSatECAL` | double | celule ECAL saturate | **mereu 0** |
| `CELLjet_NSatHCAL` | double | celule HCAL saturate | **mereu 0** |
| `CELLjet_w` | double | ponderea jetului | **mereu 1** |

#### Corecția energiei jetului (JEC)

| Ramură | Tip | Ce măsoară | Valori tipice |
|---|---|---|---|
| `CELLjet_JEC_Cor` | double | factorul de corecție aplicat energiei jetului, pentru a aduce energia reconstruită la nivelul celei adevărate | 0,85 / 1,08 / 4,2 |
| `CELLjet_JEC_PV` | double | numărul de PV-uri din eveniment folosit la corecție | 1 … 5 |
| `CELLjet_JEC_Error` | double | incertitudinea relativă a corecției | 0,03 / 0,035 / 1,4 |

#### Fracțiile de energie pe tip de particulă (`Ef*`)

Ce fracție din energia jetului provine din fiecare tip de obiect *particle flow*. Valori în [0, 1].

| Ramură | Ce măsoară | Observații |
|---|---|---|
| `CELLjet_EfCharged` | toate particulele încărcate | mediană 0,59 |
| `CELLjet_EfChargedHadron` | hadronii încărcați (π±, K±, p) | mediană 0,54 |
| `CELLjet_EfMuon` | muonii | de obicei 0; > 0 indică adesea o dezintegrare semileptonică b → μ |
| `CELLjet_EfElectron` | electronii | de obicei 0 |
| `CELLjet_EfNeutral` | toate particulele neutre | mediană 0,32 |
| `CELLjet_EfPhoton` | fotonii | mediană 0,03 |
| `CELLjet_EfPi0` | pionii neutri (total) | **mereu 0** |
| `CELLjet_EfMPi0` | π⁰ „merged” (cei doi fotoni într-un singur cluster) | |
| `CELLjet_EfRPi0` | π⁰ „resolved” (doi fotoni separați) | |
| `CELLjet_EfNHad` | hadronii neutri (ex. neutroni, K⁰_L) | |
| `CELLjet_EfNReco` | energie din calorimetre neasociată niciunei particule (*neutral recovery*) | mediană 0,10 |
| `CELLjet_EfCompo` | particulele compuse (V0) | **identic** cu `EfV0` |
| `CELLjet_EfV0` | V0-uri: K⁰_S, Λ, reconstruite din două trasee | |
| `CELLjet_EfD` | hadronii D reconstruiți explicit | **mereu 0** |
| `CELLjet_EfB` | hadronii B reconstruiți explicit | **mereu 0** |
| `CELLjet_EfBadParticle` | particulele marcate „rele” | **identic** cu `EfBadPhoton` |
| `CELLjet_EfCharged0Momentum` | trasee încărcate cu impuls 0 | **mereu 0** |
| `CELLjet_EfChargedInfMomentum` | trasee încărcate cu impuls infinit | **mereu 0** |
| `CELLjet_EfBadPhotonMatchingT` | fotoni asociați greșit unui traseu | **mereu 0** |
| `CELLjet_EfBadPhoton` | fotoni de calitate slabă | |
| `CELLjet_EfIsolatedPhoton` | fotoni izolați | mediană 0,04 |

#### Tipuri de trasee

În LHCb, un traseu *long* trece prin tot sistemul de tracking (cea mai bună măsurătoare), unul *downstream* nu are segment în VELO (ex. produse de dezintegrare ale K⁰_S, Λ), iar unul *upstream* nu ajunge după magnet (impuls mic).

| Ramură | Ce măsoară | Valori tipice |
|---|---|---|
| `CELLjet_NLongTrk` | numărul de trasee *long* | 0 / 5 / 19 |
| `CELLjet_EfLongTrk` | fracția de energie din trasee *long* | 0 / 0,53 / 1 |
| `CELLjet_NDownTrk` | numărul de trasee *downstream* | 0 / 0 / 9 |
| `CELLjet_EfDownTrk` | fracția de energie din trasee *downstream* | |
| `CELLjet_NUpTrk` | numărul de trasee *upstream* | 0 / 0 / 7 |
| `CELLjet_EfUpTrk` | fracția de energie din trasee *upstream* | |

#### Pile-up

*Pile-up* = coliziuni proton-proton suplimentare în aceeași încrucișare de pachete. Variabilele `PU_Cone*` numără traseele provenite din **alte PV-uri** decât cel al jetului, într-un con de rază ΔR = 0,6 / 1,0 / 1,5 în jurul axei jetului.

| Ramură | Ce măsoară |
|---|---|
| `CELLjet_PU_NPVs` | numărul de PV-uri din eveniment (1 … 5) |
| `CELLjet_PU_Cone06_SumPTLongTrk` | Σ pT al traseelor *long* de pile-up în conul ΔR < 0,6 [MeV] |
| `CELLjet_PU_Cone06_SumELongTrk` | Σ E al acestor trasee [MeV] |
| `CELLjet_PU_Cone06_NLongTrk` | numărul acestor trasee |
| `CELLjet_PU_Cone06_NUpVeloTrk` | numărul de trasee VELO/upstream de pile-up în con |
| `CELLjet_PU_Cone10_*` | aceleași 4 mărimi pentru conul ΔR < 1,0 |
| `CELLjet_PU_Cone15_*` | aceleași 4 mărimi pentru conul ΔR < 1,5 |

> La majoritatea evenimentelor (un singur PV) toate `PU_Cone*` sunt 0.

### 4.5 Constituenții jetului: `CELLjet_nConstituents` + `CELLjet_Constituents_*` (30)

Produse de `TupleToolJets` cu `withJetConstituents: true`. Fiecare ramură este o **listă cu câte un element per particulă din jet** (mediana: 14 particule). Sunt date la nivel de particulă, utile pentru metode care lucrează pe seturi sau secvențe (ex. *Deep Sets*, *Particle Flow Networks*, rețele pe grafuri).

| Ramură | Tip | Ce măsoară | Valori tipice |
|---|---|---|---|
| `CELLjet_nConstituents` | int32 | numărul de constituenți = lungimea listelor de mai jos | 3 / 14 / 34 |
| `CELLjet_Constituents_E` | float[] | energia constituentului [MeV] | |
| `CELLjet_Constituents_pT` | float[] | impulsul transvers [MeV] | mediană 1236 |
| `CELLjet_Constituents_pX`, `_pY`, `_pZ` | float[] | componentele impulsului [MeV] | |
| `CELLjet_Constituents_Eta` | float[] | pseudorapiditatea | 1,5 … 6,6 |
| `CELLjet_Constituents_Phi` | float[] | unghiul azimutal [rad] | |
| `CELLjet_Constituents_ID` | float[] | **codul PDG** al particulei (vezi tabelul de mai jos) | |
| `CELLjet_Constituents_Q` | float[] | sarcina electrică: −1, 0, +1 | |
| `CELLjet_Constituents_IP` | float[] | parametrul de impact cu semn față de PV [mm]. Pozitiv = traseul pare să vină din fața PV-ului, în direcția jetului (tipic pentru dezintegrări b/c) | |
| `CELLjet_Constituents_IPCHI2` | float[] | semnificația parametrului de impact | |
| `CELLjet_Constituents_IPraw` | float[] | parametrul de impact brut, înainte de convenția de semn | |
| `CELLjet_Constituents_NNe` | float[] | **ProbNN**: probabilitatea (rețea neuronală) ca particula să fie electron | `-1000` pentru neutre |
| `CELLjet_Constituents_NNmu` | float[] | ProbNN muon | `-1000` în ~94% din cazuri |
| `CELLjet_Constituents_NNpi` | float[] | ProbNN pion | `-1000` pentru neutre |
| `CELLjet_Constituents_NNk` | float[] | ProbNN kaon | `-1000` pentru neutre |
| `CELLjet_Constituents_NNp` | float[] | ProbNN proton | `-1000` pentru neutre |
| `CELLjet_Constituents_Chi2` | float[] | χ²/ndf al fitului traseului (calitatea traseului) | 0 … 4; `-1000` pentru neutre |
| `CELLjet_Constituents_QoverP` | float[] | mărime legată de sarcina / impulsul traseului. Definiția exactă nu este documentată în configurație | `-1000` pentru neutre |
| `CELLjet_Constituents_trackX`, `_trackY`, `_trackZ` | float[] | poziția unei stări de referință a traseului [mm]. Starea exactă nu e documentată | `-1000` pentru neutre |
| `CELLjet_Constituents_trackVX`, `_trackVY`, `_trackVZ` | float[] | vectorul asociat aceleiași stări; valorile sunt de ordinul impulsului (MeV). Definiția exactă nu e documentată | `-1000` pentru neutre |
| `CELLjet_Constituents_CaloNeutralEcal` | float[] | energia depusă în ECAL de particula neutră [MeV] | `-1000` pentru încărcate |
| `CELLjet_Constituents_CaloNeutralHcal2Ecal` | float[] | raportul energie HCAL / ECAL: mic pentru fotoni, mare pentru hadroni neutri | `-1000` pentru încărcate |
| `CELLjet_Constituents_CaloNeutralE49` | float[] | forma clusterului ECAL: energia celulelor 2×2 centrale / 3×3 | `-1000` pentru încărcate |
| `CELLjet_Constituents_CaloNeutralPrs` | float[] | energia depusă în preshower [MeV]: separă fotonii de hadronii neutri | `-1000` pentru încărcate |

**Codurile PDG întâlnite în `Constituents_ID`** (semnul negativ = antiparticulă):

| Cod | Particulă | Frecvență |
|---|---|---|
| 22 | foton γ | ~43% |
| ±211 | pion π± | ~40% |
| ±321 | kaon K± | ~6% |
| 111 | pion neutru π⁰ | ~3% |
| 310 | K⁰_S | ~2% |
| ±2212 | proton p | ~1,6% |
| ±11 | electron e± | ~1% |
| ±13 | muon μ± | ~0,9% |
| ±3122 | barion Λ | ~0,6% |

---

## 5. Ramuri constante, redundante sau degenerate

Merită eliminate înainte de orice analiză: nu aduc informație și pot strica metode precum standardizarea, PCA sau matricea de corelație.

**Constante (o singură valoare în tot setul):**

| Ramuri | Valoare |
|---|---|
| `nCandidate` / `totCandidates` | 0 / 1 |
| `BCType` | 3 |
| `Polarity` | constantă în fiecare fișier (dar diferă între fișiere) |
| `H_10_ID` / `CELLjet_ID` | 25 / 98 |
| `H_10_ENDVERTEX_XERR`, `_YERR`, `_ZERR`, `_COV_` | constante |
| `CELLjet_BDTTag_Tag`, `_NbTag`, `_pass` | 1 |
| `CELLjet_BDTTag_backwards` | 0 |
| `CELLjet_w` | 1 |
| `CELLjet_NSatCells`, `_NSatECAL`, `_NSatHCAL` | 0 |
| `CELLjet_EfPi0`, `_EfD`, `_EfB`, `_EfCharged0Momentum`, `_EfChargedInfMomentum`, `_EfBadPhotonMatchingT` | 0 |

**Duplicate exacte:**

| Ramură | Identică cu |
|---|---|
| `H_10_MM` | `H_10_M` |
| `CELLjet_MLoKi` | `CELLjet_M` |
| `CELLjet_MMLoKi` | `CELLjet_MM` |
| `CELLjet_EfV0` | `CELLjet_EfCompo` |
| `CELLjet_EfBadPhoton` | `CELLjet_EfBadParticle` |
| `CELLjet_ORIVX_*` | `H_10_ENDVERTEX_*` |
| `HLT1TCK`, `HLT2TCK` | `OdinTCK` |

**Degenerate** (o singură valoare în majoritatea cazurilor, NaN sau valori-santinelă): `H_10_IP/FD/DIRA_OWNPV`, `CELLjet_IP/FD/DIRA_OWNPV`, `CELLjet_FD/DIRA_ORIVX`, `CELLjet_PU_Cone*`.

**Identificatori, nu variabile fizice:** `runNumber`, `eventNumber`, `EventInSequence`, `BCID`, `GpsTime`, TCK-urile. Sunt utile pentru grupare sau verificări de stabilitate în timp, nu ca intrări în modele.

---

## 6. Arborele de luminozitate: `LumiTuple`

`GetIntegratedLuminosity/LumiTuple` are câte o intrare pentru fiecare bucată de date procesată (279 în fișierul Magnet Down).

| Ramură | Ce măsoară |
|---|---|
| `IntegratedLuminosity` | luminozitatea integrată a bucății [pb⁻¹] |
| `IntegratedLuminosityErr` | incertitudinea ei [pb⁻¹] |

Suma pe fișierul Magnet Down ≈ **162,6 ± 6,3 pb⁻¹**. Luminozitatea transformă un număr de evenimente într-o secțiune eficace: σ = N / (ε · L).

---

## 7. Variabile derivate utile (nu sunt în ntuple)

| Variabilă | Formulă | Ce măsoară |
|---|---|---|
| leading / subleading | reordonarea jeturilor după `CELLjet_PT` | jetul mai energetic vs cel mai puțin energetic |
| \|Δφ\|_jj | \|φ₁ − φ₂\|, adus în [0, π] | cât de „spate în spate” sunt jeturile; ≈ π pentru producție 2 → 2 |
| \|Δη\|_jj | \|η₁ − η₂\| | separarea în unghi polar |
| pT asymmetry | (pT₁ − pT₂) / (pT₁ + pT₂) | dezechilibrul de impuls între jeturi; mare = radiație suplimentară |
| log(fdChi2), log(ipChi2Sum) | logaritm | aduce variabilele cu cozi foarte lungi la o scară utilizabilă |

---

## 8. Ce variabile să folosești

Pentru o analiză la nivel de **jet** (ex. separarea b / c / light), un set compact și informativ:

| Grup | Variabile |
|---|---|
| Vertexul secundar | `BDTTag_m`, `BDTTag_mCor`, `BDTTag_nTrk`, `log BDTTag_fdChi2`, `log BDTTag_ipChi2Sum`, `BDTTag_tau`, `BDTTag_ptSvrJet`, `BDTTag_drSvrJet`, `BDTTag_fdrMin`, `BDTTag_absQSum` |
| Structura jetului | `NTrk`, `N90`, `MTF`, `CPF`, `JetWidth`, `NIPChi2Inf4`, `EfMuon`, `EfElectron` |
| Cinematica (de control) | `PT`, `Eta` |
| **Referință (nu ca intrare)** | `BDTTag_bdt0`, `BDTTag_bdt1`: ieșirile tagger-ului oficial. Dacă sunt folosite ca intrare, rezultatul doar reproduce tagger-ul |

Pentru o analiză la nivel de **eveniment** (ex. rezonanțe dijet): `H_10_M`, `H_10_PT`, \|Δφ\|, \|Δη\|, plus scorurile BDT ale ambelor jeturi.
