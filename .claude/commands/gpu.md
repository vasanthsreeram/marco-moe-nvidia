Manage Massed Compute GPU instances for training. Use the API at https://vm.massedcompute.com/api/v1 with the Bearer token from MASSEDCOMPUTE_API_KEY in .env.

The user's argument is: $ARGUMENTS

## Instructions

Based on the user's argument, perform one of the following actions. ALWAYS load the API key from .env first with `source .env` before any curl command.

### If the argument is "status" or "check" or empty:
1. Validate the token: `POST /account/token/validation`
2. Get billing info: `GET /account/billing`
3. List running instances: `GET /instance`
4. Display a summary: token status, billing config, and running instances with their IPs, GPU type, cost/hr, and uptime.

### If the argument is "inventory" or "gpus" or "available":
1. Fetch GPU inventory: `GET /gpu-inventory`
2. Display a formatted table showing ONLY GPUs with capacity_available > 0, sorted by price. Include: GPU name, VRAM, price/hr, vCPUs, RAM, storage, available count, and regions.

### If the argument is "images":
1. Fetch available images: `GET /images`
2. Display a formatted table of image ID, name, and description.

### If the argument starts with "launch" or "provision" or "create":
1. Parse the rest of the argument for: GPU product name, image ID, instance name, and region (default "any").
2. ALWAYS confirm with the user before launching. Show them: GPU type, price/hr, image, region.
3. After confirmation, launch via `POST /instance/launch` with JSON body: `{"imageId": <id>, "productName": "<name>", "regionName": "<region>", "instanceName": "<name>"}`.
4. Show the instance UUID from the response.
5. Poll `GET /instance` a few times to get the IP/credentials once it boots.

### If the argument starts with "ssh-keys":
1. List SSH keys: `GET /ssh-keys`
2. Display them in a table.

### If the argument starts with "terminate" or "kill" or "stop":
1. Parse instance UUID(s) from the argument.
2. ALWAYS confirm with the user before terminating. Warn that termination is permanent and destroys all data.
3. After confirmation, terminate via `POST /instance/terminate` with JSON body: `{"instanceUuids": ["<uuid>"]}`.

### If the argument starts with "restart":
1. Parse instance UUID(s) from the argument.
2. Restart via `POST /instance/restart` with JSON body: `{"instanceUuids": ["<uuid>"]}`.

## API Reference

- Base URL: `https://vm.massedcompute.com/api/v1`
- Auth header: `Authorization: Bearer $MASSEDCOMPUTE_API_KEY`
- Content-Type: `application/json`

### Key Endpoints
| Method | Path | Description |
|--------|------|-------------|
| POST | /account/token/validation | Validate token |
| GET | /account/billing | Billing info (payment method, recharge config) |
| GET | /gpu-inventory | List all GPU types, pricing, specs, availability |
| GET | /images | List available VM images |
| GET | /instance | List all running instances |
| GET | /instance/{uuid} | Get single instance details |
| POST | /instance/launch | Launch new instance |
| POST | /instance/restart | Restart instance(s) |
| POST | /instance/terminate | Terminate instance(s) — PERMANENT |
| GET | /ssh-keys | List SSH keys |
| POST | /ssh-keys | Add SSH key |
| DELETE | /ssh-keys/{id} | Delete SSH key |

### Key Image IDs for Training
| ID | Name |
|----|------|
| 29 | Jupyter Notebook |
| 84 | Ubuntu Server 22.04 w/ drivers |
| 184 | Ubuntu Server 24.04 |
| 42 | Ubuntu Server 22 - Bare |
| 18 | Ubuntu Desktop 22.04 |

### Important Notes
- There is NO stop/pause — only restart and terminate.
- Termination is permanent and destroys all data.
- If balance drops below minimum, instance auto-stops; 12hrs to fix before auto-termination.
- Spot instances are cheaper but can be interrupted.
- For multi-GPU training, prefer NVLink variants when available for better interconnect.
